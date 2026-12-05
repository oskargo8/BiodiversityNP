# Biodiversity in National Parks 🦉🌲

Data-science project on the National Park Service data (Codecademy *Biodiversity in National Parks*):
5,824 taxon records (5,541 unique species, 7 categories) and 23,296 week-long sighting counts from
**Bryce, Great Smoky Mountains, Yellowstone and Yosemite**.

The project goes beyond descriptive EDA: it combines **statistical inference**, **ecological diversity
metrics** and **five machine-learning models**, all evaluated with leakage-safe cross-validation
and reproducible from one command.

➡️ **Full results with figures: [`reports/REPORT.md`](reports/REPORT.md)**

## What's inside

| Area | Method | Question |
|---|---|---|
| Data quality | duplicate / conflict audit | Are duplicated rows errors? (No: each taxon record has its own counts) |
| Statistics | χ², Fisher + Holm, Cramér's V, Wilson CIs | Does protection depend on category? |
| Statistics | Kruskal–Wallis, Mann–Whitney, Cliff's δ | Are protected species sighted less? |
| Count model | Negative-binomial GLM (offset) | How much less? Park effects as rate ratios |
| Ecology | Shannon, Simpson, Pielou, Hill numbers + bootstrap, Bray–Curtis, rarefaction, rank–abundance | Which park is most diverse / even? How similar are parks? |
| **ML 1** | Logistic regression, random forest, gradient boosting, blend; feature ablation; permutation importance | *Will a species need protection?* + watch list of unprotected look-alikes |
| **ML 2** | Multi-class + ordinal gradient boosting (quadratic κ) | *Which conservation status?* |
| **ML 3 – NLP** | TF-IDF (words + Latin char n-grams), linear SVM / logreg / NB | *Mammal, bird or fern, from the name alone?* |
| **ML 4** | Poisson GLM vs. gradient boosting (Poisson loss), D² | *How many sightings will a species have in a park?* |
| **ML 5** | K-Means (silhouette), PCA, Isolation Forest | *Do unsupervised anomalies coincide with endangered species?* |

All supervised models use **genus-grouped stratified K-fold** (`StratifiedGroupKFold`): congeneric species
share names and often status, so random splits would leak information through the text features.
Metrics are computed on out-of-fold predictions; the class imbalance (3.2% protected) is handled with
class weights and reported with PR-AUC rather than accuracy.

## Repository layout

```
data/raw/                 species_info.csv, observations.csv
src/biodiversity/
    config.py             paths, parks, status order
    data.py               loading, cleaning, species table, quality audit
    features.py           taxonomy, abundance and text features
    stats.py              tests, CIs, negative-binomial GLM
    diversity.py          alpha/beta diversity, Hill numbers, rarefaction
    models/
        common.py         preprocessing, grouped CV, thresholds
        protection.py     ML 1 – protected or not
        status.py         ML 2 – multi-class / ordinal status
        category_nlp.py   ML 3 – category from names
        abundance.py      ML 4 – sighting-count regression
        clustering.py     ML 5 – clusters & anomaly detection
    viz.py                figures (colour-blind-safe palette)
    report.py             end-to-end pipeline + Markdown report
scripts/run_pipeline.py   CLI entry point
tests/                    pytest unit + smoke tests
reports/                  REPORT.md, metrics.json, figures/, tables/
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py      # ~3 min: writes reports/REPORT.md, figures, tables, metrics.json
python -m pytest                    # 15 tests
```

Use as a library:

```python
from biodiversity import data, features
from biodiversity.models import protection

feats = features.build_features(data.load_species_table())
res = protection.run(feats)
res.scores        # model comparison
res.watchlist     # unprotected species with the highest risk score
```

## Key findings (see the report for numbers & figures)

1. **Mammals (17%) and birds (15%) are listed most often**, vascular plants ~1%; category and protection are clearly dependent.
2. **Risk is visible in the counts**: an *Endangered* species is sighted ~70% less often than a comparable
   unprotected one in the same park; *Threatened* ~50% less. Category itself barely affects counts.
3. **Parks differ in evenness, not richness**: every park hosts all species; Yellowstone has 2.5× Bryce's sighting
   rate and the most even community, Great Smoky Mountains the least even.
4. The protection classifier reaches **ROC-AUC ≈ 0.93, PR-AUC ≈ 0.59** (vs. 0.03 random) under genus-grouped CV.
5. An Isolation Forest that never sees labels flags mostly protected species: the rarest profiles are the endangered ones.
6. From names alone, a linear SVM tells the 7 categories apart with ~90% accuracy (macro-F1 ≈ 0.77).

## Data

`data/raw/` holds the original Codecademy files, unchanged. It is a teaching dataset (7-day counts, every species present
in every park), so findings describe the data rather than real-world population trends.
