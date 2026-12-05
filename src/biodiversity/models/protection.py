"""Binary classifier: will a species need protection (any conservation status)?

Experiment design
-----------------
* target: ``is_protected`` (179 of 5 541 species, ~3.2% - heavy imbalance),
* CV: 5-fold StratifiedGroupKFold grouped by genus (no genus leakage),
* models: dummy baseline, logistic regression (sparse text + dense),
  random forest, histogram gradient boosting, and a soft-vote blend,
* feature ablation: abundance / taxonomy+meta / text / all,
* metrics on out-of-fold predictions: ROC-AUC, average precision (PR-AUC),
  balanced accuracy, best-F1 threshold, Brier score.

The out-of-fold probabilities double as a **watch list**: unprotected species
that look like protected ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .. import config
from .common import best_f1_threshold, feature_sets, grouped_cv, make_preprocessor

TARGET = "is_protected"


def candidate_models(df: pd.DataFrame) -> dict[str, Pipeline]:
    fs = feature_sets(df)
    seed = config.RANDOM_STATE
    logreg = LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)
    models = {
        "dummy (prior)": Pipeline(
            [("prep", make_preprocessor(fs["all_dense"])), ("clf", DummyClassifier(strategy="prior"))]
        ),
    }
    for name in ["abundance", "taxonomy+meta", "text", "all"]:
        models[f"logreg | {name}"] = Pipeline([("prep", make_preprocessor(fs[name])), ("clf", clone(logreg))])
    models["random forest | all_dense"] = Pipeline(
        [
            ("prep", make_preprocessor(fs["all_dense"], scale=False, dense_onehot=True)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample",
                    n_jobs=-1, random_state=seed,
                ),
            ),
        ]
    )
    models["hist gbm | all_dense"] = Pipeline(
        [
            ("prep", make_preprocessor(fs["all_dense"], scale=False, dense_onehot=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
                    class_weight="balanced", early_stopping=False, random_state=seed,
                ),
            ),
        ]
    )
    return models


@dataclass
class ProtectionResults:
    scores: pd.DataFrame
    oof: pd.DataFrame  # out-of-fold probabilities per model
    best_model: str
    threshold: float
    watchlist: pd.DataFrame
    importance: pd.DataFrame


def _oof_predict(model, X, y, groups, cv) -> np.ndarray:
    proba = np.zeros(len(y))
    for train, test in cv.split(X, y, groups):
        m = clone(model).fit(X.iloc[train], y[train])
        proba[test] = m.predict_proba(X.iloc[test])[:, 1]
    return proba


def _score(y, p) -> dict:
    thr, f1 = best_f1_threshold(y, p)
    return {
        "roc_auc": roc_auc_score(y, p),
        "avg_precision": average_precision_score(y, p),
        "best_f1": f1,
        "threshold": thr,
        "balanced_acc@thr": balanced_accuracy_score(y, p >= thr),
        "brier": brier_score_loss(y, p),
    }


def run(df: pd.DataFrame, n_splits: int = 5) -> ProtectionResults:
    y = df[TARGET].to_numpy().astype(int)
    groups = df["genus"].to_numpy()
    cv = grouped_cv(n_splits)
    models = candidate_models(df)

    oof = pd.DataFrame(index=df.index)
    rows = []
    for name, model in models.items():
        p = _oof_predict(model, df, y, groups, cv)
        oof[name] = p
        rows.append({"model": name, **_score(y, p)})

    # Soft-vote blend of the two strongest model families (rank-averaged so
    # that differently calibrated probabilities mix fairly).
    blend = (oof["logreg | all"].rank(pct=True) + oof["hist gbm | all_dense"].rank(pct=True)) / 2
    oof["blend (logreg+gbm)"] = blend
    rows.append({"model": "blend (logreg+gbm)", **_score(y, blend.to_numpy())})
    rows[-1]["brier"] = np.nan  # ranks are not probabilities

    scores = pd.DataFrame(rows).sort_values("avg_precision", ascending=False).reset_index(drop=True)
    best = scores.loc[0, "model"]
    thr = float(scores.loc[0, "threshold"])

    watch = df.loc[:, ["scientific_name", "category", "common_names_text", "conservation_status", "rel_mean"]].copy()
    watch["risk_score"] = oof[best]
    watchlist = (
        watch[~df[TARGET]].sort_values("risk_score", ascending=False).head(25).reset_index(drop=True)
    )

    importance = permutation_importances(df, y)
    return ProtectionResults(scores, oof, best, thr, watchlist, importance)


def permutation_importances(df: pd.DataFrame, y: np.ndarray, n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance (drop in average precision) of the GBM on a holdout."""
    fs = feature_sets(df)
    cols = fs["all_dense"]["num"] + fs["all_dense"]["cat"]
    model = candidate_models(df)["hist gbm | all_dense"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[cols], y, test_size=0.3, stratify=y, random_state=config.RANDOM_STATE
    )
    model.fit(X_tr, y_tr)
    res = permutation_importance(
        model, X_te, y_te, scoring="average_precision", n_repeats=n_repeats,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    return (
        pd.DataFrame({"feature": cols, "importance": res.importances_mean, "std": res.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
