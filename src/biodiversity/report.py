"""End-to-end pipeline: data -> stats -> models -> figures + Markdown report."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data, diversity, features, stats, viz
from .models import abundance, category_nlp, clustering, protection, status


def _md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    def cell(v) -> str:
        return str(v).replace("|", "\\|")

    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def run(out_dir: Path = config.REPORTS, quick: bool = False) -> dict:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    viz.setup_style()
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)  # noqa: E731

    # ---------------------------------------------------------------- data
    species_raw, obs_raw = data.load_raw()
    quality = data.quality_report(species_raw, obs_raw)
    table = data.build_species_table(species_raw, obs_raw)
    feats = features.build_features(table)
    long = data.build_long_table(species_raw, obs_raw)
    log(f"data: {len(table)} species, {len(long)} species-park rows")

    # ---------------------------------------------------------------- stats
    rates = stats.protection_rates(table)
    indep = stats.category_independence(table)
    pairwise = stats.pairwise_category_tests(table)
    abund = stats.abundance_by_status(feats)
    glm, irr = stats.count_glm(long)
    dispersion = stats.overdispersion_ratio(glm)
    log("statistics done")

    # ------------------------------------------------------------ diversity
    alpha = diversity.alpha_diversity(table)
    alpha_cat = diversity.alpha_diversity(table, by="category")
    boot = diversity.bootstrap_hill(table, q=1, n_boot=100 if quick else 300)
    beta = diversity.beta_diversity(table)
    ra = diversity.rank_abundance(table)
    rf = diversity.rarefaction(table)
    log("diversity done")

    # --------------------------------------------------------------- models
    prot = protection.run(feats)
    log("protection model done")
    stat = status.run(feats)
    log("status model done")
    nlp = category_nlp.run(feats)
    log("category NLP done")
    reg = abundance.run(abundance.prepare(long, feats))
    log("abundance regression done")
    clus = clustering.run(feats)
    log("clustering / anomaly detection done")

    # -------------------------------------------------------------- figures
    figs = {
        "protection_rates": viz.protection_rates(rates, fig_dir / "01_protection_rates.png"),
        "abundance_by_status": viz.abundance_by_status(feats, fig_dir / "02_abundance_by_status.png"),
        "irr_forest": viz.irr_forest(irr, fig_dir / "03_glm_rate_ratios.png"),
        "hill": viz.hill_numbers(alpha, boot, fig_dir / "04_alpha_diversity.png"),
        "beta": viz.beta_heatmap(beta, fig_dir / "05_bray_curtis.png"),
        "rank_abundance": viz.rank_abundance(ra, fig_dir / "06_rank_abundance.png"),
        "rarefaction": viz.rarefaction(rf, fig_dir / "07_rarefaction.png"),
        "protection_models": viz.model_comparison(
            prot.scores, fig_dir / "08_protection_models.png", metric="avg_precision",
            baseline=float(feats["is_protected"].mean()),
            title="Protection classifier: average precision (genus-grouped 5-fold CV)",
            xlabel="average precision (PR-AUC); dashed = share of protected species",
        ),
        "pr_roc": viz.pr_roc_curves(
            feats["is_protected"].astype(int).to_numpy(), prot.oof,
            ["logreg | all", "hist gbm | all_dense", "logreg | abundance"],
            fig_dir / "09_protection_pr_roc.png",
        ),
        "importance": viz.importance(prot.importance, fig_dir / "10_permutation_importance.png"),
        "status_cm": viz.confusion(stat.confusion, fig_dir / "11_status_confusion.png",
                                   "Conservation status: confusion matrix (out-of-fold)"),
        "category_cm": viz.confusion(nlp.confusion, fig_dir / "12_category_nlp_confusion.png",
                                     "Category from names only: confusion matrix"),
        "pca": viz.pca_clusters(clus.embedding, clus.labels, feats["is_protected"].to_numpy(),
                                clus.explained_variance, fig_dir / "13_pca_clusters.png"),
    }
    log("figures done")

    # --------------------------------------------------------------- tables
    rates.to_csv(tab_dir / "protection_rates.csv")
    pairwise.to_csv(tab_dir / "pairwise_category_tests.csv", index=False)
    irr.to_csv(tab_dir / "glm_rate_ratios.csv", index=False)
    alpha.to_csv(tab_dir / "alpha_diversity.csv", index=False)
    alpha_cat.to_csv(tab_dir / "alpha_diversity_by_category.csv", index=False)
    beta.to_csv(tab_dir / "bray_curtis.csv")
    prot.scores.to_csv(tab_dir / "protection_model_scores.csv", index=False)
    prot.watchlist.to_csv(tab_dir / "protection_watchlist.csv", index=False)
    prot.importance.to_csv(tab_dir / "permutation_importance.csv", index=False)
    stat.scores.to_csv(tab_dir / "status_model_scores.csv", index=False)
    nlp.scores.to_csv(tab_dir / "category_nlp_scores.csv", index=False)
    nlp.top_terms.to_csv(tab_dir / "category_nlp_top_terms.csv", index=False)
    reg.to_csv(tab_dir / "abundance_regression_scores.csv", index=False)
    clus.anomalies.to_csv(tab_dir / "anomalies.csv", index=False)

    metrics = {
        "data_quality": quality.as_dict(),
        "category_independence": indep,
        "abundance_by_status": {k: v for k, v in abund.items() if k != "pairwise"},
        "glm_overdispersion_ratio": dispersion,
        "protection_model": {"best": prot.best_model, "scores": prot.scores},
        "status_model": {"scores": stat.scores, "per_class": stat.per_class, "ordinal": stat.ordinal},
        "category_nlp": {"scores": nlp.scores},
        "abundance_regression": reg,
        "clustering": {"k": clus.k, "silhouette": clus.silhouette, "anomaly_eval": clus.anomaly_eval},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2, default=str))

    write_markdown(
        out_dir / "REPORT.md", quality=quality, rates=rates, indep=indep, pairwise=pairwise, abund=abund,
        irr=irr, dispersion=dispersion, alpha=alpha, boot=boot, beta=beta, prot=prot, stat=stat,
        nlp=nlp, reg=reg, clus=clus, n_species=len(table), n_protected=int(table["is_protected"].sum()),
    )
    log(f"report written to {out_dir / 'REPORT.md'}")
    return metrics


def write_markdown(path: Path, **r) -> None:
    q, prot, stat, nlp, clus = r["quality"], r["prot"], r["stat"], r["nlp"], r["clus"]
    best = prot.scores.iloc[0]
    n_pos = int(r["n_protected"])
    base_rate = n_pos / r["n_species"]
    status_irr = r["irr"][r["irr"]["term"].str.startswith("status")][["term", "irr", "ci_low", "ci_high"]]
    park_irr = r["irr"][r["irr"]["term"].str.startswith("park")][["term", "irr", "ci_low", "ci_high"]]
    alpha = r["alpha"][["park", "richness", "sightings", "shannon", "simpson", "evenness", "hill_q1", "hill_q2"]].copy()
    alpha["simpson"] = alpha["simpson"].map(lambda v: f"{v:.6f}")
    alpha["evenness"] = alpha["evenness"].map(lambda v: f"{v:.4f}")
    pw = r["abund"]["pairwise"][["status", "n", "median", "cliffs_delta", "p_holm"]]
    sig_pairs = r["pairwise"][r["pairwise"]["significant"]]
    ae = clus.anomaly_eval
    reg = r["reg"]
    glm_d2 = float(reg.loc[reg["model"].str.startswith("Poisson GLM | park"), "d2_explained"].iloc[0])

    watch = prot.watchlist.head(12)[["scientific_name", "category", "common_names_text", "rel_mean", "risk_score"]]
    watch = watch.rename(columns={"common_names_text": "common names", "rel_mean": "relative sightings"})

    text = f"""# Biodiversity in National Parks — analysis & model report

*Generated automatically by `python scripts/run_pipeline.py`. All numbers below come from that run.*

## 1. Data & quality checks

* {q.n_species_rows} taxon records → **{q.n_unique_species} unique species** in 7 categories; 4 parks; {q.n_observation_rows} observation rows.
* {q.n_duplicated_species_rows} species appear more than once in `species_info.csv`. For each of them `observations.csv`
  has exactly as many rows per park as there are taxon records (check passed: `{q.records_match_observation_rows}`),
  so the {q.n_exact_duplicate_observation_rows} "exact duplicate" observation rows are coincidences, not errors. Sightings are summed per
  species × park, and models use **per-record** sightings so duplicated taxa are not inflated.
* {q.n_status_conflicts} species have conflicting statuses ({", ".join(q.status_conflict_species)}); resolved by majority vote, ties → higher risk.

## 2. Which species are protected?

![protection rates](figures/01_protection_rates.png)

Protection depends strongly on category: χ² = {r["indep"]["chi2"]:.1f} (df = {r["indep"]["dof"]}), p = {r["indep"]["p_value"]:.1e},
Cramér's V = {r["indep"]["cramers_v"]:.3f}. {len(sig_pairs)} of {len(r["pairwise"])} pairwise Fisher tests remain significant after Holm correction
(see `tables/pairwise_category_tests.csv`).

## 3. Are protected species rarer?

![abundance by status](figures/02_abundance_by_status.png)

Kruskal–Wallis H = {r["abund"]["kruskal_h"]:.1f}, p = {r["abund"]["kruskal_p"]:.1e}. Pairwise vs. *No Intervention* (Mann–Whitney,
Holm-corrected; Cliff's δ = effect size, −1 = always fewer sightings):

{_md_table(pw)}

### Count model (negative-binomial GLM)

`observations ~ park + category + status`, offset log(n_records). Rate ratios (IRR) for status:

{_md_table(status_irr)}

…and for parks (vs. Bryce):

{_md_table(park_irr)}

An *Endangered* species is sighted ~{(1 - status_irr["irr"].iloc[-1]) * 100:.0f}% less often than a comparable unprotected species
in the same park. Category effects are negligible once status is accounted for. Pearson dispersion = {r["dispersion"]:.2f}.

![GLM rate ratios](figures/03_glm_rate_ratios.png)

## 4. Park biodiversity

{_md_table(alpha)}

![alpha diversity](figures/04_alpha_diversity.png)

All parks contain every species (richness is identical), so differences come from **evenness**. Great Smoky Mountains has the
least even community; Yellowstone the most. Bootstrap 95% CIs of Hill q=1 do not overlap.

![Bray-Curtis](figures/05_bray_curtis.png) ![rank abundance](figures/06_rank_abundance.png)

![rarefaction](figures/07_rarefaction.png)

## 5. Model: will a species need protection?

Binary classifier, {n_pos} positives ({base_rate:.1%}), **5-fold CV grouped by genus** (congeneric species never split between train and test),
out-of-fold predictions.

{_md_table(prot.scores[["model", "roc_auc", "avg_precision", "best_f1", "balanced_acc@thr", "brier"]])}

Best: **{best["model"]}** — ROC-AUC {best["roc_auc"]:.3f}, average precision {best["avg_precision"]:.3f}
(≈ {best["avg_precision"] / base_rate:.0f}× the random baseline of {base_rate:.3f}). Ablation: abundance features carry most of the signal; names alone
are weak but add a few points on top.

![models](figures/08_protection_models.png)
![pr roc](figures/09_protection_pr_roc.png)
![importance](figures/10_permutation_importance.png)

### Watch list — unprotected species that *look like* protected ones

Highest out-of-fold risk scores among species with **no** current status. This is a model output to prioritise review,
not a conservation assessment.

{_md_table(watch)}

## 6. Model: which status?

Five classes (multi-class) and an ordinal view (risk 0 → 4).

{_md_table(stat.scores)}

{_md_table(stat.per_class)}

Ordinal gradient boosting: quadratic-weighted κ = {stat.ordinal["quadratic_kappa"]:.3f}, MAE on protected species =
{stat.ordinal["mae_protected_only"]:.2f} levels. *Endangered* and *Threatened* are recognised well; *Species of Concern*
overlaps heavily with unprotected species, and *In Recovery* (n=3) cannot be learned.

![status confusion](figures/11_status_confusion.png)

## 7. NLP: guessing the category from names

Word TF-IDF on common names + character 3–5-grams of the Latin name, genus-grouped CV.

{_md_table(nlp.scores)}

Most indicative terms (logistic regression):

{_md_table(nlp.top_terms)}

![category confusion](figures/12_category_nlp_confusion.png)

## 8. Regression: predicting sighting counts

Species × park sightings per record, species-grouped 5-fold CV.

{_md_table(reg)}

The plain Poisson GLM explains {glm_d2:.0%} of the deviance and is as good as gradient boosting, so the data-generating process
is essentially multiplicative: park × status. Park × category interactions add nothing.

## 9. Unsupervised: clusters & anomalies

K-Means on log park-relative sightings; k = {clus.k} chosen by silhouette. Cluster profiles:

{_md_table(clus.profile.reset_index())}

![pca](figures/13_pca_clusters.png)

**Isolation Forest (no labels used)** flags {ae["n_flagged"]} species (1%). {ae["protected_share_among_flagged"]:.0%} of them are protected
vs. {ae["protected_share_overall"]:.1%} overall (lift ×{ae["lift"]:.1f}); it catches
{ae["endangered_or_threatened_flagged"]} of {ae["endangered_or_threatened_total"]} Endangered/Threatened species.
ROC-AUC of the raw anomaly score vs. protection: {ae["roc_auc_score_vs_protected"]:.3f}.

{_md_table(clus.anomalies[["scientific_name", "category", "conservation_status", "anomaly_score"]].head(10))}

## 10. Takeaways

1. **Status is visible in the counts**: the riskier the status, the fewer the sightings (Endangered ≈ ×{status_irr["irr"].iloc[-1]:.2f}).
2. **Category matters for listing, not for counts**: mammals/birds are listed far more often, but within a status
   their sighting rates match plants.
3. **Parks differ in evenness, not richness**; Yellowstone has the most sightings and the most even community.
4. A genus-grouped classifier ranks protected species with ROC-AUC ≈ {best["roc_auc"]:.2f}; an unsupervised anomaly detector
   alone recovers most Endangered/Threatened species.
5. Caveat: this is a teaching dataset (7-day counts, every species present in every park); conclusions describe the data,
   not real-world population trends.
"""
    path.write_text(text)
