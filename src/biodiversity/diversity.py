"""Ecological diversity metrics.

Each park is treated as a *community*: the abundance vector is the number of
sightings per species. We compute the classic alpha-diversity indices, Hill
numbers with bootstrap confidence intervals, and beta-diversity
(dissimilarity) between parks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import obs_columns


def _proportions(counts) -> np.ndarray:
    x = np.asarray(counts, dtype=float)
    x = x[x > 0]
    return x / x.sum()


def shannon(counts) -> float:
    p = _proportions(counts)
    return float(-(p * np.log(p)).sum())


def simpson(counts) -> float:
    """Gini-Simpson index: probability two random sightings are different species."""
    p = _proportions(counts)
    return float(1 - (p**2).sum())


def pielou_evenness(counts) -> float:
    s = int((np.asarray(counts) > 0).sum())
    return float(shannon(counts) / np.log(s)) if s > 1 else 0.0


def hill_number(counts, q: float) -> float:
    """Effective number of species of order q (q=0 richness, 1 exp-Shannon, 2 inv-Simpson)."""
    p = _proportions(counts)
    if q == 1:
        return float(np.exp(-(p * np.log(p)).sum()))
    return float((p**q).sum() ** (1 / (1 - q)))


def alpha_diversity(table: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Alpha diversity for every park (optionally within each ``by`` group)."""
    rows = []
    groups = [(None, table)] if by is None else table.groupby(by)
    for key, sub in groups:
        for col in obs_columns(sub):
            counts = sub[col].to_numpy()
            row = {
                "park": col.removeprefix("obs_"),
                "richness": int((counts > 0).sum()),
                "sightings": int(counts.sum()),
                "shannon": shannon(counts),
                "simpson": simpson(counts),
                "evenness": pielou_evenness(counts),
                "hill_q1": hill_number(counts, 1),
                "hill_q2": hill_number(counts, 2),
            }
            if by is not None:
                row[by] = key
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_hill(
    table: pd.DataFrame, q: float = 1, n_boot: int = 300, seed: int = config.RANDOM_STATE
) -> pd.DataFrame:
    """Bootstrap 95% CI (basic method) of Hill numbers by resampling sightings.

    Resampling sightings (multinomial) mimics re-running the 7-day survey.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for col in obs_columns(table):
        counts = table[col].to_numpy()
        n = counts.sum()
        p = counts / n
        boots = [hill_number(rng.multinomial(n, p), q) for _ in range(n_boot)]
        plug_in = hill_number(counts, q)
        q_lo, q_hi = np.percentile(boots, [2.5, 97.5])
        # Resampling makes communities look less even, so plug-in diversity is
        # biased downward. Report the bias-corrected estimate and the basic
        # (reverse-percentile) bootstrap interval, which contains it.
        rows.append(
            {
                "park": col.removeprefix("obs_"),
                "q": q,
                "plug_in": plug_in,
                "estimate": 2 * plug_in - float(np.mean(boots)),
                "ci_low": 2 * plug_in - q_hi,
                "ci_high": 2 * plug_in - q_lo,
            }
        )
    return pd.DataFrame(rows)


def bray_curtis(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.abs(a - b).sum() / (a + b).sum())


def beta_diversity(table: pd.DataFrame, normalise: bool = True) -> pd.DataFrame:
    """Pairwise Bray-Curtis dissimilarity between parks.

    With ``normalise=True`` each park's counts are converted to relative
    abundance first, so the large total of Yellowstone does not dominate.
    """
    cols = obs_columns(table)
    mat = table[cols].to_numpy(float)
    if normalise:
        mat = mat / mat.sum(axis=0, keepdims=True)
    names = [c.removeprefix("obs_") for c in cols]
    out = pd.DataFrame(0.0, index=names, columns=names)
    for i in range(len(cols)):
        for j in range(len(cols)):
            out.iloc[i, j] = bray_curtis(mat[:, i], mat[:, j])
    return out


def rank_abundance(table: pd.DataFrame) -> pd.DataFrame:
    """Rank-abundance (Whittaker) curve data per park, relative abundance."""
    frames = []
    for col in obs_columns(table):
        counts = np.sort(table[col].to_numpy())[::-1]
        frames.append(
            pd.DataFrame(
                {
                    "park": col.removeprefix("obs_"),
                    "rank": np.arange(1, len(counts) + 1),
                    "rel_abundance": counts / counts.sum(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def rarefaction(
    table: pd.DataFrame, depths=None, n_iter: int = 20, seed: int = config.RANDOM_STATE
) -> pd.DataFrame:
    """Expected species richness when subsampling ``depth`` sightings.

    Uses the exact (Hurlbert) expectation via log-binomials, so it is
    deterministic; ``n_iter``/``seed`` are kept for API stability.
    """
    from scipy.special import gammaln

    def log_comb(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    rows = []
    for col in obs_columns(table):
        counts = table[col].to_numpy()
        counts = counts[counts > 0]
        n = counts.sum()
        ds = depths if depths is not None else np.unique(np.geomspace(10, n, 40).astype(int))
        for d in ds:
            if d > n:
                continue
            # E[S_d] = sum_i 1 - C(n - n_i, d) / C(n, d)
            with np.errstate(invalid="ignore"):
                miss = np.where(n - counts >= d, np.exp(log_comb(n - counts, d) - log_comb(n, d)), 0.0)
            rows.append({"park": col.removeprefix("obs_"), "depth": int(d), "expected_richness": float((1 - miss).sum())})
    return pd.DataFrame(rows)
