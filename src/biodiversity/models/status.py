"""Multi-class model of the conservation status + an ordinal risk score.

Two views of the same question:

* **multi-class** - which of the 5 statuses? (macro-F1, confusion matrix),
* **ordinal** - regress the risk level 0..4 and check rank agreement
  (Spearman rho, quadratic weighted kappa), which respects the fact that
  confusing *Endangered* with *Threatened* is a smaller error than with
  *No Intervention*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.pipeline import Pipeline

from .. import config
from .common import feature_sets, grouped_cv, make_preprocessor


@dataclass
class StatusResults:
    scores: pd.DataFrame
    confusion: pd.DataFrame
    per_class: pd.DataFrame
    ordinal: dict


def _models(df):
    fs = feature_sets(df)
    seed = config.RANDOM_STATE
    return {
        "logreg | all": Pipeline(
            [
                ("prep", make_preprocessor(fs["all"])),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=4000)),
            ]
        ),
        "hist gbm | all_dense": Pipeline(
            [
                ("prep", make_preprocessor(fs["all_dense"], scale=False, dense_onehot=True)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05, max_iter=250, max_leaf_nodes=15, l2_regularization=1.0,
                        class_weight="balanced", early_stopping=False, random_state=seed,
                    ),
                ),
            ]
        ),
    }


def run(df: pd.DataFrame, n_splits: int = 5) -> StatusResults:
    labels = [s for s in config.STATUS_ORDER if s in set(df["conservation_status"])]
    y = df["conservation_status"].to_numpy()
    groups = df["genus"].to_numpy()
    # Stratify on the binary target: some statuses are too rare (n=3) for
    # 5-fold stratification on the multi-class label.
    strat = (df["conservation_status"] != config.NO_INTERVENTION).to_numpy()
    cv = grouped_cv(n_splits)

    rows, preds = [], {}
    for name, model in _models(df).items():
        pred = np.empty(len(y), dtype=object)
        for train, test in cv.split(df, strat, groups):
            m = clone(model).fit(df.iloc[train], y[train])
            pred[test] = m.predict(df.iloc[test])
        preds[name] = pred
        rows.append(
            {
                "model": name,
                "macro_f1": f1_score(y, pred, average="macro", labels=labels),
                "balanced_acc": balanced_accuracy_score(y, pred),
                "weighted_f1": f1_score(y, pred, average="weighted"),
            }
        )
    scores = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    best_pred = preds[scores.loc[0, "model"]]
    cm = pd.DataFrame(confusion_matrix(y, best_pred, labels=labels), index=labels, columns=labels)
    per_class = pd.DataFrame(
        {
            "status": labels,
            "support": [int((y == s).sum()) for s in labels],
            "f1": f1_score(y, best_pred, labels=labels, average=None),
        }
    )
    return StatusResults(scores, cm, per_class, ordinal_risk(df, cv, strat, groups))


def ordinal_risk(df, cv, strat, groups) -> dict:
    fs = feature_sets(df)
    risk = df["conservation_status"].map(config.STATUS_RISK).to_numpy(float)
    # Up-weight rare risk levels so the regressor does not collapse to 0.
    counts = pd.Series(risk).value_counts()
    weights = pd.Series(risk).map(len(risk) / (len(counts) * counts)).to_numpy()
    model = Pipeline(
        [
            ("prep", make_preprocessor(fs["all_dense"], scale=False, dense_onehot=True)),
            (
                "reg",
                HistGradientBoostingRegressor(
                    learning_rate=0.05, max_iter=250, max_leaf_nodes=15, random_state=config.RANDOM_STATE
                ),
            ),
        ]
    )
    pred = np.zeros(len(risk))
    for train, test in cv.split(df, strat, groups):
        m = clone(model).fit(df.iloc[train], risk[train], reg__sample_weight=weights[train])
        pred[test] = m.predict(df.iloc[test])
    rounded = np.clip(np.rint(pred), 0, len(config.STATUS_ORDER) - 1)
    rho, p = spearmanr(risk, pred)
    return {
        "spearman_rho": float(rho),
        "spearman_p": float(p),
        "quadratic_kappa": float(cohen_kappa_score(risk, rounded, weights="quadratic")),
        "mae_protected_only": float(mean_absolute_error(risk[risk > 0], pred[risk > 0])),
        "mean_pred_by_status": {
            s: float(pred[risk == i].mean()) for s, i in config.STATUS_RISK.items() if (risk == i).any()
        },
    }
