"""NLP: predict the taxonomic category from names alone.

Can a model tell a bird from a fern only from "Olive-Sided Flycatcher" and
"Contopus borealis"? Inputs are word TF-IDF of common names and character
n-grams of the Latin name. Evaluated with genus-grouped CV, so the model
cannot simply memorise genera, it has to generalise from morphology of the
words (e.g. Latin endings like *-aceae*, *-ella*, English words like
*warbler*, *sedge*).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .. import config
from .common import text_vectorizer


@dataclass
class CategoryResults:
    scores: pd.DataFrame
    confusion: pd.DataFrame
    top_terms: pd.DataFrame
    examples: pd.DataFrame


def _models():
    return {
        "majority class": DummyClassifier(strategy="most_frequent"),
        "complement NB": ComplementNB(alpha=0.3),
        "logreg": LogisticRegression(C=5.0, class_weight="balanced", max_iter=4000),
        "linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
    }


def run(df: pd.DataFrame, n_splits: int = 5) -> CategoryResults:
    y = df["category"].to_numpy()
    groups = df["genus"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    labels = sorted(set(y))

    rows, preds = [], {}
    for name, clf in _models().items():
        pipe = Pipeline([("text", text_vectorizer()), ("clf", clf)])
        pred = np.empty(len(y), dtype=object)
        for train, test in cv.split(df, y, groups):
            m = clone(pipe).fit(df.iloc[train], y[train])
            pred[test] = m.predict(df.iloc[test])
        preds[name] = pred
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro"),
            }
        )
    scores = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    best = scores.loc[0, "model"]
    cm = pd.DataFrame(confusion_matrix(y, preds[best], labels=labels), index=labels, columns=labels)

    # Interpretability: refit logistic regression on everything, top terms.
    pipe = Pipeline([("text", text_vectorizer()), ("clf", _models()["logreg"])]).fit(df, y)
    top_terms = _top_terms(pipe, k=8)

    wrong = df.loc[preds[best] != y, ["scientific_name", "common_names_text", "category"]].copy()
    wrong["predicted"] = preds[best][preds[best] != y]
    examples = wrong.sample(min(12, len(wrong)), random_state=config.RANDOM_STATE).reset_index(drop=True)
    return CategoryResults(scores, cm, top_terms, examples)


def _top_terms(pipe: Pipeline, k: int = 8) -> pd.DataFrame:
    union = pipe.named_steps["text"]
    names = []
    for prefix, sub in union.transformer_list:
        vocab = sub.named_steps["tfidf"].get_feature_names_out()
        tag = "word" if prefix == "common_words" else "latin"
        names.extend(f"{tag}:{v}" for v in vocab)
    names = np.array(names)
    clf = pipe.named_steps["clf"]
    rows = []
    for cls, coef in zip(clf.classes_, clf.coef_):
        top = np.argsort(coef)[::-1][:k]
        rows.append({"category": cls, "top_terms": ", ".join(names[top])})
    return pd.DataFrame(rows)
