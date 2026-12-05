"""Unit tests on small hand-made data + smoke tests on the real data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biodiversity import config, data, diversity, features, stats


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def toy():
    species = pd.DataFrame(
        {
            "category": ["Mammal", "Mammal", "Bird", "Vascular Plant", "Vascular Plant"],
            "scientific_name": ["Canis lupus", "Canis lupus", "Falco sparverius", "Carex nigra", "Abies lasiocarpa var. arizonica"],
            "common_names": ["Gray Wolf", "Gray Wolf, Wolf", "American Kestrel", None, "Corkbark Fir"],
            "conservation_status": ["Endangered", "In Recovery", None, None, "Species of Concern"],
        }
    )
    rows = []
    counts = {"Canis lupus": [10, 20], "Falco sparverius": [100], "Carex nigra": [150], "Abies lasiocarpa var. arizonica": [80]}
    for name, cs in counts.items():
        for park in config.PARKS:
            for c in cs:
                rows.append({"scientific_name": name, "park_name": park, "observations": c})
    return species, pd.DataFrame(rows)


@pytest.fixture(scope="module")
def real():
    species, obs = data.load_raw()
    table = data.build_species_table(species, obs)
    return species, obs, table, features.build_features(table)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def test_species_table_dedupes_and_sums(toy):
    species, obs = toy
    t = data.build_species_table(species, obs).set_index("scientific_name")
    assert len(t) == 4
    wolf = t.loc["Canis lupus"]
    assert wolf["n_records"] == 2
    assert wolf["obs_Bryce"] == 30  # 10 + 20
    assert wolf["total_obs"] == 120
    assert wolf["common_names"] == ["Gray Wolf", "Wolf"]
    # Tie between Endangered / In Recovery -> higher risk wins.
    assert wolf["conservation_status"] == "Endangered"
    assert wolf["status_conflict"]
    assert t.loc["Carex nigra", "conservation_status"] == config.NO_INTERVENTION
    assert not t.loc["Carex nigra", "is_protected"]


def test_quality_report(toy):
    species, obs = toy
    q = data.quality_report(species, obs)
    assert q.n_unique_species == 4
    assert q.records_match_observation_rows
    assert q.status_conflict_species == ["Canis lupus"]


def test_long_table_shape(toy):
    species, obs = toy
    long = data.build_long_table(species, obs)
    assert len(long) == 4 * len(config.PARKS)
    assert set(long["park"]) == set(config.PARK_SHORT.values())


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name, rank, genus",
    [
        ("Canis lupus", "species", "Canis"),
        ("Abies lasiocarpa var. arizonica", "variety", "Abies"),
        ("Clethrionomys gapperi gapperi", "subspecies", "Clethrionomys"),
        ("Carex sp.", "genus_only", "Carex"),
    ],
)
def test_parse_scientific_name(name, rank, genus):
    parsed = features.parse_scientific_name(name)
    assert parsed["rank"] == rank
    assert parsed["genus"] == genus


def test_abundance_features_are_park_normalised(toy):
    species, obs = toy
    f = features.build_features(data.build_species_table(species, obs))
    rel_cols = [f"rel_{p}" for p in config.PARK_SHORT.values()]
    # Same counts in every park -> identical relative values, zero spread.
    assert np.allclose(f[rel_cols].std(axis=1), 0)
    shares = f[[f"share_{p}" for p in config.PARK_SHORT.values()]].sum(axis=1)
    assert np.allclose(shares, 1)


# --------------------------------------------------------------------------- #
# Diversity & stats
# --------------------------------------------------------------------------- #
def test_diversity_indices_known_values():
    even = [10, 10, 10, 10]
    assert diversity.shannon(even) == pytest.approx(np.log(4))
    assert diversity.simpson(even) == pytest.approx(0.75)
    assert diversity.pielou_evenness(even) == pytest.approx(1.0)
    for q in (0, 1, 2):
        assert diversity.hill_number(even, q) == pytest.approx(4)
    uneven = [97, 1, 1, 1]
    assert diversity.hill_number(uneven, 2) < diversity.hill_number(uneven, 1) < diversity.hill_number(uneven, 0)


def test_bray_curtis():
    assert diversity.bray_curtis([1, 2, 3], [1, 2, 3]) == 0
    assert diversity.bray_curtis([1, 0], [0, 1]) == 1


def test_rarefaction_monotone(real):
    _, _, table, _ = real
    rf = diversity.rarefaction(table.head(300))
    for _, g in rf.groupby("park"):
        assert g["expected_richness"].is_monotonic_increasing
        assert g["expected_richness"].iloc[-1] == pytest.approx(300, rel=1e-6)


def test_holm_and_wilson():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    lo, hi = stats.wilson_ci(5, 10)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1


# --------------------------------------------------------------------------- #
# Real-data smoke tests
# --------------------------------------------------------------------------- #
def test_real_data_shapes(real):
    species, obs, table, feats = real
    assert len(species) == 5824 and len(obs) == 23296
    assert len(table) == 5541
    assert table["total_obs"].sum() == obs["observations"].sum()
    assert feats["is_protected"].sum() == 179


def test_endangered_species_are_rarer(real):
    *_, feats = real
    res = stats.abundance_by_status(feats)
    assert res["kruskal_p"] < 1e-10
    endangered = res["pairwise"].set_index("status").loc["Endangered"]
    assert endangered["cliffs_delta"] < -0.9


def test_protection_model_beats_baseline(real):
    from biodiversity.models import common, protection
    from sklearn.base import clone

    *_, feats = real
    model = protection.candidate_models(feats)["logreg | abundance"]
    y = feats["is_protected"].astype(int).to_numpy()
    p = protection._oof_predict(clone(model), feats, y, feats["genus"].to_numpy(), common.grouped_cv(3))
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, p) > 0.85
