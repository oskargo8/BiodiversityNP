"""Static figures (matplotlib) for the report.

Palette: a colour-blind-validated categorical order, a single-hue blue ramp
for magnitude/ordinal data, recessive grid and axes, thin marks, direct
labels where there are few series.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # step 250 -> 700
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#b3b3b3"
SEQ_CMAP = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)

PARK_COLORS = {p: SERIES[i] for i, p in enumerate(config.PARK_SHORT.values())}
STATUS_COLORS = dict(zip(config.STATUS_ORDER, ORDINAL))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": TEXT_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def protection_rates(rates: pd.DataFrame, path: Path) -> Path:
    r = rates.sort_values("rate")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(r))
    ax.barh(y, r["rate"] * 100, color=SERIES[0], height=0.55)
    ax.errorbar(
        r["rate"] * 100, y,
        xerr=[(r["rate"] - r["ci_low"]) * 100, (r["ci_high"] - r["rate"]) * 100],
        fmt="none", ecolor=TEXT_2, elinewidth=1.2, capsize=3,
    )
    for yi, (rate, k, n) in enumerate(zip(r["rate"], r["protected"], r["n"])):
        ax.text(r["ci_high"].iloc[yi] * 100 + 0.6, yi, f"{rate:.1%}  ({k}/{n})", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(y, r.index)
    ax.set_xlabel("species with a conservation status (%), 95% Wilson CI")
    ax.set_xlim(0, max(r["ci_high"]) * 100 + 9)
    ax.grid(axis="y", visible=False)
    ax.set_title("Mammals and birds are protected most often")
    return _save(fig, path)


def irr_forest(tidy: pd.DataFrame, path: Path) -> Path:
    t = tidy[tidy["term"] != "Intercept"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(t))
    color = [SERIES[7] if term.startswith("status") else SERIES[0] for term in t["term"]]
    ax.hlines(y, t["ci_low"], t["ci_high"], color=TEXT_2, linewidth=1.5)
    ax.scatter(t["irr"], y, color=color, s=40, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(1, color=NEUTRAL, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 3], ["0.25", "0.5", "1", "2", "3"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(y, t["term"])
    ax.set_xlabel("incidence rate ratio vs. baseline (log scale)  —  baseline: Bryce / Vascular Plant / No Intervention")
    ax.grid(axis="y", visible=False)
    ax.set_title("Negative-binomial GLM: what drives sighting counts")
    return _save(fig, path)


def abundance_by_status(df: pd.DataFrame, path: Path) -> Path:
    order = [s for s in config.STATUS_ORDER if s in set(df["conservation_status"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    rng = np.random.default_rng(0)
    for i, s in enumerate(order):
        v = df.loc[df["conservation_status"] == s, "rel_mean"].to_numpy()
        if len(v) > 400:
            v_plot = rng.choice(v, 400, replace=False)
        else:
            v_plot = v
        ax.scatter(
            v_plot, i + rng.uniform(-0.18, 0.18, len(v_plot)), s=9, alpha=0.55,
            color=STATUS_COLORS[s], edgecolor="none",
        )
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.hlines(i, q1, q3, color=TEXT, linewidth=3)
        ax.plot(med, i, "o", color="white", markeredgecolor=TEXT, markersize=7, zorder=4)
        ax.text(1.75, i, f"n={len(v)}", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 1.9)
    ax.axvline(1, color=NEUTRAL, linewidth=1, linestyle="--")
    ax.set_xlabel("sightings relative to a typical species in the same park (1 = park median)")
    ax.grid(axis="y", visible=False)
    ax.set_title("The higher the risk, the fewer the sightings")
    return _save(fig, path)


def beta_heatmap(beta: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    im = ax.imshow(beta.to_numpy(), cmap=SEQ_CMAP, vmin=0)
    ax.set_xticks(range(len(beta)), beta.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(beta)), beta.index)
    ax.grid(False)
    vmax = beta.to_numpy().max()
    for i in range(len(beta)):
        for j in range(len(beta)):
            v = beta.iloc[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9, color="white" if v > vmax * 0.6 else TEXT)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Bray–Curtis dissimilarity")
    ax.set_title("Community dissimilarity between parks")
    return _save(fig, path)


def rank_abundance(ra: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    for park, g in ra.groupby("park"):
        ax.plot(g["rank"], g["rel_abundance"] * 100, color=PARK_COLORS[park], label=park, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("species rank (most → least sighted)")
    ax.set_ylabel("share of park's sightings (%)")
    ax.legend(loc="lower left", ncols=2)
    ax.set_title("Rank–abundance curves: Great Smoky is the least even")
    return _save(fig, path)


def hill_numbers(alpha: pd.DataFrame, boot: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
    a = alpha.set_index("park").loc[list(config.PARK_SHORT.values())]
    b = boot.set_index("park").loc[a.index]
    for ax, col, title in zip(
        axes, ["shannon", "evenness", "hill_q1"], ["Shannon H'", "Pielou evenness J'", "Hill q=1, bias-corrected ±95% CI"]
    ):
        colors = [PARK_COLORS[p] for p in a.index]
        values = b["estimate"] if col == "hill_q1" else a[col]
        ax.bar(range(len(a)), values, color=colors, width=0.6)
        top = values
        if col == "hill_q1":
            lower = np.clip(b["estimate"] - b["ci_low"], 0, None)
            upper = np.clip(b["ci_high"] - b["estimate"], 0, None)
            ax.errorbar(range(len(a)), b["estimate"], yerr=[lower, upper], fmt="none", ecolor=TEXT, capsize=3)
            top = b["ci_high"]
        lo = values.min()
        span = top.max() - lo
        ax.set_ylim(lo - span * 1.5, top.max() + span * 0.6)
        ax.set_xticks(range(len(a)), a.index, rotation=25, ha="right")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Alpha diversity per park (y-axes zoomed: differences are small)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def rarefaction(rf: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    for park, g in rf.groupby("park"):
        ax.plot(g["depth"], g["expected_richness"], color=PARK_COLORS[park], label=park)
        ax.text(g["depth"].iloc[-1] * 1.05, g["expected_richness"].iloc[-1], park, fontsize=9, va="center", color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xlabel("number of sightings sampled (log)")
    ax.set_ylabel("expected species richness")
    ax.legend(loc="upper left")
    ax.set_title("Rarefaction: richness saturates after ~100k sightings")
    return _save(fig, path)


def model_comparison(scores: pd.DataFrame, path: Path, metric: str = "avg_precision", baseline: float | None = None,
                     title: str = "", xlabel: str = "") -> Path:
    s = scores.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(s) + 1.2))
    colors = [SERIES[0] if not m.startswith(("dummy", "majority", "intercept")) else NEUTRAL for m in s["model"]]
    ax.barh(range(len(s)), s[metric], color=colors, height=0.6)
    for i, v in enumerate(s[metric]):
        ax.text(v + s[metric].max() * 0.01, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT_2)
    if baseline is not None:
        ax.axvline(baseline, color=NEUTRAL, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(s)), s["model"])
    ax.set_xlim(0, s[metric].max() * 1.15)
    ax.set_xlabel(xlabel or metric)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    return _save(fig, path)


def pr_roc_curves(y, oof: pd.DataFrame, models: list[str], path: Path) -> Path:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for i, m in enumerate(models):
        p, r, _ = precision_recall_curve(y, oof[m])
        fpr, tpr, _ = roc_curve(y, oof[m])
        a1.plot(r, p, color=SERIES[i], label=f"{m} (AP={average_precision_score(y, oof[m]):.2f})")
        a2.plot(fpr, tpr, color=SERIES[i], label=m)
    a1.axhline(np.mean(y), color=NEUTRAL, linestyle="--", linewidth=1)
    a1.text(0.98, np.mean(y) + 0.02, "random", ha="right", fontsize=8, color=TEXT_2)
    a2.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1)
    a1.set(xlabel="recall", ylabel="precision", title="Precision–recall (out-of-fold)")
    a2.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (out-of-fold)")
    a1.legend(fontsize=8, loc="upper right")
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def importance(imp: pd.DataFrame, path: Path, top: int = 12) -> Path:
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(range(len(t)), t["importance"], xerr=t["std"], color=SERIES[0], height=0.6,
            error_kw={"ecolor": TEXT_2, "elinewidth": 1})
    ax.set_yticks(range(len(t)), t["feature"])
    ax.set_xlabel("drop in average precision when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title("What the protection model relies on (permutation importance)")
    return _save(fig, path)


def confusion(cm: pd.DataFrame, path: Path, title: str, normalise: bool = True) -> Path:
    m = cm.to_numpy(float)
    shown = m / m.sum(axis=1, keepdims=True) if normalise else m
    fig, ax = plt.subplots(figsize=(0.75 * len(cm) + 3, 0.6 * len(cm) + 2.2))
    im = ax.imshow(shown, cmap=SEQ_CMAP, vmin=0, vmax=1 if normalise else None)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(cm)), cm.index)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = shown[i, j]
            label = f"{v:.0%}\n({int(m[i, j])})" if normalise else f"{int(m[i, j])}"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else TEXT)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of true class" if normalise else "count")
    ax.set_title(title)
    return _save(fig, path)


def pca_clusters(emb: np.ndarray, labels: np.ndarray, protected: np.ndarray, evr, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in np.unique(labels):
        m = labels == k
        ax.scatter(emb[m, 0], emb[m, 1], s=6, alpha=0.35, color=SERIES[int(k) % 3], edgecolor="none", label=f"cluster {k}")
    ax.scatter(emb[protected, 0], emb[protected, 1], s=22, facecolor="none", edgecolor=TEXT, linewidth=0.9,
               label="protected species")
    ax.set_xlabel(f"PC1 ({evr[0]:.0%} variance) — overall sighting level")
    ax.set_ylabel(f"PC2 ({evr[1]:.0%} variance)")
    ax.legend(loc="upper right", markerscale=2)
    ax.set_title("Park-occurrence profiles: protected species sit on the rare side")
    return _save(fig, path)
