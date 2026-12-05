"""Statistical inference: protection rates, independence tests, count GLMs."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from . import config


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def protection_rates(table: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    g = table.groupby(by)["is_protected"].agg(["sum", "count"]).rename(columns={"sum": "protected", "count": "n"})
    g["rate"] = g["protected"] / g["n"]
    cis = [wilson_ci(k, n) for k, n in zip(g["protected"], g["n"])]
    g["ci_low"] = [c[0] for c in cis]
    g["ci_high"] = [c[1] for c in cis]
    return g.sort_values("rate", ascending=False)


def cramers_v(contingency: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(contingency, correction=False)[0]
    n = contingency.sum()
    r, k = contingency.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def category_independence(table: pd.DataFrame) -> dict:
    """Global chi-square: is protection independent of category?"""
    ct = pd.crosstab(table["category"], table["is_protected"]).to_numpy()
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": cramers_v(ct)}


def pairwise_category_tests(table: pd.DataFrame) -> pd.DataFrame:
    """All category pairs: Fisher exact test on protected vs not, Holm-corrected."""
    rows = []
    cats = sorted(table["category"].unique())
    for a, b in itertools.combinations(cats, 2):
        sub = table[table["category"].isin([a, b])]
        ct = pd.crosstab(sub["category"], sub["is_protected"]).reindex(columns=[False, True], fill_value=0)
        odds, p = stats.fisher_exact(ct.to_numpy())
        rows.append({"category_a": a, "category_b": b, "odds_ratio": odds, "p_value": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p_value"])
    res["significant"] = res["p_holm"] < 0.05
    return res.sort_values("p_holm")


def cliffs_delta(x, y) -> float:
    """Effect size in [-1, 1]: P(X > Y) - P(X < Y)."""
    x = np.asarray(x)
    y = np.asarray(y)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def abundance_by_status(table: pd.DataFrame, value: str = "log_rel_mean") -> dict:
    """Do protected statuses have fewer sightings? Kruskal-Wallis + pairwise vs baseline."""
    groups = {s: g[value].to_numpy() for s, g in table.groupby("conservation_status")}
    h, p = stats.kruskal(*groups.values())
    base = groups[config.NO_INTERVENTION]
    rows = []
    for status in config.STATUS_ORDER[1:]:
        if status not in groups:
            continue
        x = groups[status]
        p_mw = stats.mannwhitneyu(x, base, alternative="two-sided").pvalue
        rows.append(
            {
                "status": status,
                "n": len(x),
                "median": float(np.median(x)),
                "baseline_median": float(np.median(base)),
                "cliffs_delta": cliffs_delta(x, base),
                "p_value": float(p_mw),
            }
        )
    pairwise = pd.DataFrame(rows)
    pairwise["p_holm"] = holm(pairwise["p_value"])
    risk = table["conservation_status"].map(config.STATUS_RISK)
    rho, p_rho = stats.spearmanr(risk, table[value])
    return {
        "kruskal_h": float(h),
        "kruskal_p": float(p),
        "spearman_rho_risk": float(rho),
        "spearman_p": float(p_rho),
        "pairwise": pairwise,
    }


def count_glm(long: pd.DataFrame, family: str = "negbin"):
    """Count regression of sightings on park, category and status.

    ``observations ~ park + category + status`` with offset log(n_records),
    so coefficients are log incidence-rate ratios per taxon record.
    Returns (fitted model, tidy IRR table).
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = long.copy()
    df["status"] = pd.Categorical(df["conservation_status"], categories=config.STATUS_ORDER)
    df["offset"] = np.log(df["n_records"])
    formula = (
        "observations ~ C(park, Treatment('Bryce')) + C(category, Treatment('Vascular Plant'))"
        " + C(status, Treatment('No Intervention'))"
    )
    fam = sm.families.Poisson() if family == "poisson" else sm.families.NegativeBinomial(alpha=_estimate_nb_alpha(df))
    model = smf.glm(formula, data=df, family=fam, offset=df["offset"]).fit()
    ci = model.conf_int()
    tidy = pd.DataFrame(
        {
            "term": model.params.index,
            "irr": np.exp(model.params.values),
            "ci_low": np.exp(ci[0].values),
            "ci_high": np.exp(ci[1].values),
            "p_value": model.pvalues.values,
        }
    )
    tidy["term"] = (
        tidy["term"]
        .str.replace(r"C\((\w+), Treatment\('[^']+'\)\)\[T\.", r"\1=", regex=True)
        .str.rstrip("]")
    )
    return model, tidy


def _estimate_nb_alpha(df: pd.DataFrame) -> float:
    """Method-of-moments NB dispersion from a Poisson fit's residuals."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    pois = smf.glm(
        "observations ~ C(park) + C(category) + C(status)",
        data=df,
        family=sm.families.Poisson(),
        offset=df["offset"],
    ).fit()
    mu = pois.mu
    y = df["observations"].to_numpy()
    # Var = mu + alpha mu^2  =>  alpha = sum((y-mu)^2 - y) / sum(mu^2)
    alpha = float(np.sum((y - mu) ** 2 - y) / np.sum(mu**2))
    return max(alpha, 1e-6)


def overdispersion_ratio(model) -> float:
    """Pearson chi2 / df_resid; ~1 means the variance assumption fits."""
    return float(model.pearson_chi2 / model.df_resid)
