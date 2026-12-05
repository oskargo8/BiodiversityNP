# Biodiversity in National Parks — analysis & model report

*Generated automatically by `python scripts/run_pipeline.py`. All numbers below come from that run.*

## 1. Data & quality checks

* 5824 taxon records → **5541 unique species** in 7 categories; 4 parks; 23296 observation rows.
* 283 species appear more than once in `species_info.csv`. For each of them `observations.csv`
  has exactly as many rows per park as there are taxon records (check passed: `True`),
  so the 15 "exact duplicate" observation rows are coincidences, not errors. Sightings are summed per
  species × park, and models use **per-record** sightings so duplicated taxa are not inflated.
* 2 species have conflicting statuses (Canis lupus, Oncorhynchus mykiss); resolved by majority vote, ties → higher risk.

## 2. Which species are protected?

![protection rates](figures/01_protection_rates.png)

Protection depends strongly on category: χ² = 426.7 (df = 6), p = 5.1e-89,
Cramér's V = 0.277. 9 of 21 pairwise Fisher tests remain significant after Holm correction
(see `tables/pairwise_category_tests.csv`).

## 3. Are protected species rarer?

![abundance by status](figures/02_abundance_by_status.png)

Kruskal–Wallis H = 239.3, p = 1.3e-50. Pairwise vs. *No Intervention* (Mann–Whitney,
Holm-corrected; Cliff's δ = effect size, −1 = always fewer sightings):

| status | n | median | cliffs_delta | p_holm |
| --- | --- | --- | --- | --- |
| Species of Concern | 151 | -0.114 | -0.601 | 0.000 |
| In Recovery | 3 | -0.174 | -0.900 | 0.001 |
| Threatened | 10 | -0.693 | -0.999 | 0.000 |
| Endangered | 15 | -1.354 | -1.000 | 0.000 |

### Count model (negative-binomial GLM)

`observations ~ park + category + status`, offset log(n_records). Rate ratios (IRR) for status:

| term | irr | ci_low | ci_high |
| --- | --- | --- | --- |
| status=Species of Concern | 0.895 | 0.885 | 0.905 |
| status=In Recovery | 0.819 | 0.758 | 0.886 |
| status=Threatened | 0.519 | 0.495 | 0.545 |
| status=Endangered | 0.278 | 0.265 | 0.291 |

…and for parks (vs. Bryce):

| term | irr | ci_low | ci_high |
| --- | --- | --- | --- |
| park=Great Smoky | 0.749 | 0.745 | 0.754 |
| park=Yellowstone | 2.505 | 2.494 | 2.517 |
| park=Yosemite | 1.499 | 1.491 | 1.506 |

An *Endangered* species is sighted ~72% less often than a comparable unprotected species
in the same park. Category effects are negligible once status is accounted for. Pearson dispersion = 1.69.

![GLM rate ratios](figures/03_glm_rate_ratios.png)

## 4. Park biodiversity

| park | richness | sightings | shannon | simpson | evenness | hill_q1 | hill_q2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bryce | 5541 | 576025 | 8.580 | 0.999804 | 0.9954 | 5326.364 | 5096.068 |
| Great Smoky | 5541 | 431820 | 8.565 | 0.999798 | 0.9936 | 5242.299 | 4958.861 |
| Yellowstone | 5541 | 1443562 | 8.597 | 0.999810 | 0.9974 | 5416.826 | 5254.512 |
| Yosemite | 5541 | 863332 | 8.592 | 0.999808 | 0.9967 | 5386.670 | 5198.949 |

![alpha diversity](figures/04_alpha_diversity.png)

All parks contain every species (richness is identical), so differences come from **evenness**. Great Smoky Mountains has the
least even community; Yellowstone the most. Bootstrap 95% CIs of Hill q=1 do not overlap.

![Bray-Curtis](figures/05_bray_curtis.png) ![rank abundance](figures/06_rank_abundance.png)

![rarefaction](figures/07_rarefaction.png)

## 5. Model: will a species need protection?

Binary classifier, 179 positives (3.2%), **5-fold CV grouped by genus** (congeneric species never split between train and test),
out-of-fold predictions.

| model | roc_auc | avg_precision | best_f1 | balanced_acc@thr | brier |
| --- | --- | --- | --- | --- | --- |
| blend (logreg+gbm) | 0.928 | 0.592 | 0.589 | 0.758 |  |
| logreg \| all | 0.937 | 0.589 | 0.570 | 0.752 | 0.044 |
| random forest \| all_dense | 0.931 | 0.578 | 0.560 | 0.772 | 0.021 |
| hist gbm \| all_dense | 0.905 | 0.559 | 0.561 | 0.775 | 0.026 |
| logreg \| abundance | 0.906 | 0.476 | 0.446 | 0.689 | 0.115 |
| logreg \| taxonomy+meta | 0.798 | 0.114 | 0.238 | 0.718 | 0.157 |
| logreg \| text | 0.663 | 0.065 | 0.117 | 0.601 | 0.081 |
| dummy (prior) | 0.498 | 0.032 | 0.063 | 0.500 | 0.031 |

Best: **blend (logreg+gbm)** — ROC-AUC 0.928, average precision 0.592
(≈ 18× the random baseline of 0.032). Ablation: abundance features carry most of the signal; names alone
are weak but add a few points on top.

![models](figures/08_protection_models.png)
![pr roc](figures/09_protection_pr_roc.png)
![importance](figures/10_permutation_importance.png)

### Watch list — unprotected species that *look like* protected ones

Highest out-of-fold risk scores among species with **no** current status. This is a model output to prioritise review,
not a conservation assessment.

| scientific_name | category | common names | relative sightings | risk_score |
| --- | --- | --- | --- | --- |
| Seiurus aurocapilla | Bird | Ovenbird | 0.707 | 0.994 |
| Empidonax oberholseri | Bird | Dusky Flycatcher | 0.801 | 0.993 |
| Manfreda virginica | Vascular Plant | False Aloe | 0.826 | 0.992 |
| Falco sparverius | Bird | American Kestrel | 0.864 | 0.992 |
| Dendroica tigrina | Bird | Cape May Warbler | 0.809 | 0.991 |
| Arenaria interpres | Bird | Ruddy Turnstone | 0.854 | 0.991 |
| Marmota flaviventris | Mammal | Yellow-Bellied Marmot | 0.847 | 0.989 |
| Aspidoscelis tigris munda | Reptile | California (Western) Whiptail | 0.753 | 0.989 |
| Contopus borealis | Bird | Olive-Sided Flycatcher | 0.901 | 0.988 |
| Alces alces | Mammal | Eurasian Elk \| Moose | 0.872 | 0.988 |
| Ammodramus leconteii | Bird | Le Conte's Sparrow | 0.940 | 0.988 |
| Lythrurus lirus | Fish | Mountain Shiner | 0.946 | 0.988 |

## 6. Model: which status?

Five classes (multi-class) and an ordinal view (risk 0 → 4).

| model | macro_f1 | balanced_acc | weighted_f1 |
| --- | --- | --- | --- |
| logreg \| all | 0.639 | 0.694 | 0.948 |
| hist gbm \| all_dense | 0.571 | 0.572 | 0.965 |

| status | support | f1 |
| --- | --- | --- |
| No Intervention | 5362 | 0.966 |
| Species of Concern | 151 | 0.363 |
| In Recovery | 3 | 0.000 |
| Threatened | 10 | 0.900 |
| Endangered | 15 | 0.966 |

Ordinal gradient boosting: quadratic-weighted κ = 0.711, MAE on protected species =
0.45 levels. *Endangered* and *Threatened* are recognised well; *Species of Concern*
overlaps heavily with unprotected species, and *In Recovery* (n=3) cannot be learned.

![status confusion](figures/11_status_confusion.png)

## 7. NLP: guessing the category from names

Word TF-IDF on common names + character 3–5-grams of the Latin name, genus-grouped CV.

| model | accuracy | macro_f1 |
| --- | --- | --- |
| linear SVM | 0.905 | 0.767 |
| logreg | 0.891 | 0.737 |
| complement NB | 0.813 | 0.668 |
| majority class | 0.769 | 0.124 |

Most indicative terms (logistic regression):

| category | top_terms |
| --- | --- |
| Amphibian | word:salamander, word:toad, word:frog, word:spadefoot, word:treefrog, word:newt, word:salamanders, word:bullfrog |
| Bird | word:warbler, word:sparrow, word:owl, word:flycatcher, word:wren, word:sandpiper, word:swallow, word:thrasher |
| Fish | word:shiner, word:chub, word:trout, word:bass, word:dace, word:sucker, word:darter, word:mosquitofish |
| Mammal | word:bat, word:shrew, word:mouse, word:squirrel, word:vole, word:myotis, word:skunk, word:chipmunk |
| Nonvascular Plant | word:moss, word:sphagnum, word:bazzania, word:cephalozia, word:calypogeja, word:anastrophyllum, word:phaeoceros, latin:um  |
| Reptile | word:snake, word:turtle, word:lizard, word:skink, word:rattlesnake, word:kingsnake, word:racer, word:california |
| Vascular Plant | word:sedge, word:grass, word:rush, latin:um , latin:ia , word:fern, word:aster, word:bulrush |

![category confusion](figures/12_category_nlp_confusion.png)

## 8. Regression: predicting sighting counts

Species × park sightings per record, species-grouped 5-fold CV.

| model | poisson_deviance | d2_explained | mae |
| --- | --- | --- | --- |
| Poisson GLM \| park+category+status | 3.442 | 0.897 | 15.768 |
| Poisson GLM \| + park x category | 3.446 | 0.897 | 15.773 |
| HistGBM (poisson loss) \| rich | 3.486 | 0.896 | 15.850 |
| intercept only | 33.520 | 0.000 | 58.730 |

The plain Poisson GLM explains 90% of the deviance and is as good as gradient boosting, so the data-generating process
is essentially multiplicative: park × status. Park × category interactions add nothing.

## 9. Unsupervised: clusters & anomalies

K-Means on log park-relative sightings; k = 2 chosen by silhouette. Cluster profiles:

| cluster | n | protected_rate | median_rel_Bryce | median_rel_Great Smoky | median_rel_Yellowstone | median_rel_Yosemite |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 3653 | 0.012 | 1.051 | 1.108 | 1.008 | 1.020 |
| 1 | 1888 | 0.072 | 0.869 | 0.770 | 0.988 | 0.953 |

![pca](figures/13_pca_clusters.png)

**Isolation Forest (no labels used)** flags 56 species (1%). 48% of them are protected
vs. 3.2% overall (lift ×14.9); it catches
25 of 25 Endangered/Threatened species.
ROC-AUC of the raw anomaly score vs. protection: 0.754.

| scientific_name | category | conservation_status | anomaly_score |
| --- | --- | --- | --- |
| Grus americana | Bird | Endangered | 0.829 |
| Myotis sodalis | Mammal | Endangered | 0.826 |
| Canis rufus | Mammal | Endangered | 0.826 |
| Picoides borealis | Bird | Endangered | 0.825 |
| Rana sierrae | Amphibian | Endangered | 0.824 |
| Vermivora bachmanii | Bird | Endangered | 0.823 |
| Chasmistes liorus | Fish | Endangered | 0.821 |
| Gymnogyps californianus | Bird | Endangered | 0.821 |
| Noturus baileyi | Fish | Endangered | 0.819 |
| Glaucomys sabrinus coloratus | Mammal | Endangered | 0.817 |

## 10. Takeaways

1. **Status is visible in the counts**: the riskier the status, the fewer the sightings (Endangered ≈ ×0.28).
2. **Category matters for listing, not for counts**: mammals/birds are listed far more often, but within a status
   their sighting rates match plants.
3. **Parks differ in evenness, not richness**; Yellowstone has the most sightings and the most even community.
4. A genus-grouped classifier ranks protected species with ROC-AUC ≈ 0.93; an unsupervised anomaly detector
   alone recovers most Endangered/Threatened species.
5. Caveat: this is a teaching dataset (7-day counts, every species present in every park); conclusions describe the data,
   not real-world population trends.
