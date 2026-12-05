"""Unsupervised analysis of species' park-occurrence profiles.

Each species is described by its park-normalised sighting levels
(``rel_<park>``, log-transformed). We

* pick the number of clusters for K-Means by silhouette score,
* project to 2D with PCA for plotting,
* check whether clusters are enriched for protected species,
* flag unusual profiles with an Isolation Forest (anomaly detection).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .. import config


@dataclass
class ClusterResults:
    silhouette: pd.DataFrame
    k: int
    labels: np.ndarray
    embedding: np.ndarray
    explained_variance: np.ndarray
    profile: pd.DataFrame
    anomalies: pd.DataFrame
    anomaly_eval: dict


def profile_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in df.columns if c.startswith("rel_") and c.removeprefix("rel_") in config.PARK_SHORT.values()]
    X = np.log(df[cols].clip(lower=1e-3).to_numpy(float))
    return StandardScaler().fit_transform(X), cols


def run(df: pd.DataFrame, k_range=range(2, 9), sample: int = 3000) -> ClusterResults:
    X, cols = profile_matrix(df)
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)

    sil = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
        sil.append({"k": k, "silhouette": silhouette_score(X[idx], km.labels_[idx]), "inertia": km.inertia_})
    sil = pd.DataFrame(sil)
    k = int(sil.loc[sil["silhouette"].idxmax(), "k"])
    km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)

    pca = PCA(n_components=2, random_state=config.RANDOM_STATE).fit(X)
    emb = pca.transform(X)

    prof = df[cols].copy()
    prof["cluster"] = km.labels_
    prof["is_protected"] = df["is_protected"].to_numpy()
    profile = prof.groupby("cluster").agg(
        n=("is_protected", "size"),
        protected_rate=("is_protected", "mean"),
        **{f"median_{c}": (c, "median") for c in cols},
    )

    iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=config.RANDOM_STATE).fit(X)
    score = -iso.score_samples(X)
    flagged = iso.predict(X) == -1
    y = df["is_protected"].to_numpy()
    anomaly_eval = {
        "n_flagged": int(flagged.sum()),
        "protected_share_among_flagged": float(y[flagged].mean()),
        "protected_share_overall": float(y.mean()),
        "lift": float(y[flagged].mean() / y.mean()),
        "roc_auc_score_vs_protected": float(roc_auc_score(y, score)),
        "endangered_or_threatened_flagged": int(
            df.loc[flagged, "conservation_status"].isin(["Endangered", "Threatened"]).sum()
        ),
        "endangered_or_threatened_total": int(df["conservation_status"].isin(["Endangered", "Threatened"]).sum()),
    }
    anomalies = df[["scientific_name", "category", "conservation_status", *cols]].copy()
    anomalies["anomaly_score"] = score
    anomalies = anomalies.sort_values("anomaly_score", ascending=False).head(15).reset_index(drop=True)
    return ClusterResults(sil, k, km.labels_, emb, pca.explained_variance_ratio_, profile, anomalies, anomaly_eval)
