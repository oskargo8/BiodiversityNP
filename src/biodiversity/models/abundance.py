"""Regression of sighting counts (species x park).

Compares a statistical count model with machine-learning regressors under
the same grouped CV (all 4 parks of a species stay in the same fold):

* intercept-only Poisson baseline,
* Poisson GLM ``park + category + status`` (log link, offset log n_records),
* the same GLM with park x category interactions,
* HistGradientBoosting with Poisson loss on richer features.

Metric: mean Poisson deviance and D^2 (fraction of deviance explained).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures

from .. import config
from .common import to_float


def _per_record_target(long: pd.DataFrame) -> np.ndarray:
    return (long["observations"] / long["n_records"]).to_numpy(float)


def prepare(long: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Attach taxonomy/meta columns from the species-level feature table."""
    keep = ["scientific_name", "rank", "genus_size", "n_common_names", "n_name_tokens"]
    return long.merge(features[keep], on="scientific_name", how="left")


def _models():
    cats = ["park", "category", "conservation_status"]
    onehot = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)])
    interact = ColumnTransformer(
        [
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            (
                "pc",
                Pipeline(
                    [
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
                    ]
                ),
                ["park", "category"],
            ),
        ]
    )
    rich = ColumnTransformer(
        [
            (
                "oh",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cats + ["rank"],
            ),
            ("num", FunctionTransformer(to_float), ["genus_size", "n_common_names", "n_name_tokens"]),
        ]
    )
    return {
        "Poisson GLM | park+category+status": Pipeline(
            [("prep", onehot), ("reg", PoissonRegressor(alpha=1e-6, max_iter=1000))]
        ),
        "Poisson GLM | + park x category": Pipeline(
            [("prep", interact), ("reg", PoissonRegressor(alpha=1e-6, max_iter=1000))]
        ),
        "HistGBM (poisson loss) | rich": Pipeline(
            [
                ("prep", rich),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                        random_state=config.RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def run(long: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    y = _per_record_target(long)
    groups = long["scientific_name"].to_numpy()
    cv = GroupKFold(n_splits=n_splits)

    preds = {"intercept only": np.zeros(len(y))}
    for train, test in cv.split(long, y, groups):
        preds["intercept only"][test] = y[train].mean()
    for name, model in _models().items():
        p = np.zeros(len(y))
        for train, test in cv.split(long, y, groups):
            p[test] = model.fit(long.iloc[train], y[train]).predict(long.iloc[test])
        preds[name] = np.clip(p, 1e-6, None)

    null_dev = mean_poisson_deviance(y, preds["intercept only"])
    rows = []
    for name, p in preds.items():
        dev = mean_poisson_deviance(y, p)
        rows.append(
            {
                "model": name,
                "poisson_deviance": dev,
                "d2_explained": 1 - dev / null_dev,
                "mae": mean_absolute_error(y, p),
            }
        )
    return pd.DataFrame(rows).sort_values("poisson_deviance").reset_index(drop=True)
