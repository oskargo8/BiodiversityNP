"""Shared building blocks for the models: feature matrices, CV, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .. import config
from ..features import BOOLEAN_META, CATEGORICAL_META, NUMERIC_META, abundance_columns


def to_float(x):
    return np.asarray(x, dtype=float)


def select_common_names(d):
    return d["common_names_text"].fillna("")


def select_scientific_name(d):
    return d["scientific_name"].fillna("")


def feature_sets(df: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """Named groups of columns, so experiments can ablate feature families."""
    abundance = abundance_columns(df)
    meta_num = NUMERIC_META + BOOLEAN_META
    return {
        "abundance": {"num": abundance, "cat": [], "text": False},
        "taxonomy+meta": {"num": meta_num, "cat": CATEGORICAL_META, "text": False},
        "text": {"num": [], "cat": [], "text": True},
        "all": {"num": abundance + meta_num, "cat": CATEGORICAL_META, "text": True},
        "all_dense": {"num": abundance + meta_num, "cat": CATEGORICAL_META, "text": False},
    }


def text_vectorizer(max_features: int = 4000) -> FeatureUnion:
    """Word TF-IDF on common names + char n-grams on the scientific name."""
    return FeatureUnion(
        [
            (
                "common_words",
                Pipeline(
                    [
                        ("select", FunctionTransformer(select_common_names)),
                        ("tfidf", TfidfVectorizer(min_df=2, max_features=max_features, sublinear_tf=True)),
                    ]
                ),
            ),
            (
                "sci_chars",
                Pipeline(
                    [
                        ("select", FunctionTransformer(select_scientific_name)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                max_features=max_features, sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )


def make_preprocessor(spec: dict, scale: bool = True, dense_onehot: bool = False) -> ColumnTransformer:
    transformers = []
    if spec["num"]:
        num_steps = [("float", FunctionTransformer(to_float))]
        if scale:
            num_steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), spec["num"]))
    if spec["cat"]:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_onehot), spec["cat"])
        )
    if spec["text"]:
        transformers.append(("text", text_vectorizer(), ["common_names_text", "scientific_name"]))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3 if not dense_onehot else 0.0)


def grouped_cv(n_splits: int = 5, seed: int = config.RANDOM_STATE) -> StratifiedGroupKFold:
    """Stratified CV that keeps a whole genus in one fold.

    Congeneric species share names and often status, so a random split would
    leak information through the text features and inflate scores.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def best_f1_threshold(y_true, proba) -> tuple[float, float]:
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thresholds[i]), float(f1[i])
