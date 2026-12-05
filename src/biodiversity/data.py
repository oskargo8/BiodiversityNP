"""Loading, cleaning and reshaping the National Park Service data.

The raw data consists of two tables:

* ``species_info.csv`` - one row per *taxon record*: category, scientific name,
  common names and conservation status (empty = no intervention).
* ``observations.csv`` - number of sightings of a scientific name in a park
  during the past 7 days.

Important quirk: 283 scientific names appear more than once in
``species_info.csv`` (synonyms / sub-taxa sharing a binomial). For a species
with *k* taxon records, ``observations.csv`` contains exactly *k* rows per
park, i.e. each taxon record has its own sighting count. Rows that look like
exact duplicates in ``observations.csv`` are therefore *not* errors - they are
two records that happen to have the same count. We keep them and aggregate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(
    species_path=config.SPECIES_FILE, observations_path=config.OBSERVATIONS_FILE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both CSV files exactly as they are on disk."""
    species = pd.read_csv(species_path)
    observations = pd.read_csv(observations_path)
    return species, observations


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _split_common_names(value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    seen: dict[str, None] = {}
    for part in value.split(","):
        name = " ".join(part.strip().split())
        if name:
            seen.setdefault(name, None)
    return list(seen)


def clean_species(species: pd.DataFrame) -> pd.DataFrame:
    """Normalise text columns and fill the missing status."""
    out = species.copy()
    for col in ["category", "scientific_name", "common_names"]:
        out[col] = out[col].astype("string").str.strip()
    out["conservation_status"] = (
        out["conservation_status"].fillna(config.NO_INTERVENTION).astype("string")
    )
    return out


def _resolve_status(statuses: pd.Series) -> str:
    """Most frequent status; ties broken towards the higher-risk status."""
    counts = statuses.value_counts()
    top = counts[counts == counts.max()].index
    return max(top, key=lambda s: config.STATUS_RISK.get(s, -1))


def build_species_table(
    species: pd.DataFrame, observations: pd.DataFrame
) -> pd.DataFrame:
    """One row per scientific name with per-park sighting totals.

    Columns: ``scientific_name, category, conservation_status, common_names
    (list), n_records, status_conflict, obs_<park short name>..., total_obs``.
    """
    species = clean_species(species)

    grouped = species.groupby("scientific_name", sort=True)
    table = pd.DataFrame(
        {
            "category": grouped["category"].agg(lambda s: s.mode().iloc[0]),
            "conservation_status": grouped["conservation_status"].agg(_resolve_status),
            "status_conflict": grouped["conservation_status"].nunique() > 1,
            "n_records": grouped.size(),
            "common_names": grouped["common_names"].agg(
                lambda s: list(dict.fromkeys(n for v in s for n in _split_common_names(v)))
            ),
        }
    )

    wide = (
        observations.groupby(["scientific_name", "park_name"])["observations"]
        .sum()
        .unstack("park_name")
        .reindex(columns=config.PARKS)
        .fillna(0)
        .astype(int)
    )
    wide.columns = [f"obs_{config.PARK_SHORT[c]}" for c in wide.columns]

    table = table.join(wide, how="left")
    obs_cols = obs_columns(table)
    table[obs_cols] = table[obs_cols].fillna(0).astype(int)
    table["total_obs"] = table[obs_cols].sum(axis=1)
    table["is_protected"] = table["conservation_status"] != config.NO_INTERVENTION
    return table.reset_index()


def build_long_table(species: pd.DataFrame, observations: pd.DataFrame) -> pd.DataFrame:
    """Species-park long table (one row per species x park) for GLMs / plots."""
    table = build_species_table(species, observations)
    obs_cols = obs_columns(table)
    long = table.melt(
        id_vars=["scientific_name", "category", "conservation_status", "is_protected", "n_records"],
        value_vars=obs_cols,
        var_name="park",
        value_name="observations",
    )
    long["park"] = long["park"].str.removeprefix("obs_")
    return long


def obs_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("obs_")]


# --------------------------------------------------------------------------- #
# Data quality
# --------------------------------------------------------------------------- #
@dataclass
class QualityReport:
    n_species_rows: int
    n_unique_species: int
    n_duplicated_species_rows: int
    n_status_conflicts: int
    status_conflict_species: list[str]
    n_observation_rows: int
    n_exact_duplicate_observation_rows: int
    n_duplicate_species_park_keys: int
    records_match_observation_rows: bool
    missing_in_observations: list[str] = field(default_factory=list)
    missing_in_species: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def quality_report(species: pd.DataFrame, observations: pd.DataFrame) -> QualityReport:
    species = clean_species(species)
    status_nunique = species.groupby("scientific_name")["conservation_status"].nunique()
    conflicts = sorted(status_nunique[status_nunique > 1].index)

    # Does every species have exactly n_records observation rows in each park?
    records = species.groupby("scientific_name").size()
    per_park = observations.groupby(["scientific_name", "park_name"]).size().unstack()
    consistent = bool(per_park.apply(lambda col: col.eq(records.reindex(col.index))).all().all())

    sp_names = set(species["scientific_name"])
    ob_names = set(observations["scientific_name"])
    return QualityReport(
        n_species_rows=len(species),
        n_unique_species=species["scientific_name"].nunique(),
        n_duplicated_species_rows=int(species["scientific_name"].duplicated().sum()),
        n_status_conflicts=len(conflicts),
        status_conflict_species=conflicts,
        n_observation_rows=len(observations),
        n_exact_duplicate_observation_rows=int(observations.duplicated().sum()),
        n_duplicate_species_park_keys=int(
            observations.duplicated(["scientific_name", "park_name"]).sum()
        ),
        records_match_observation_rows=consistent,
        missing_in_observations=sorted(sp_names - ob_names),
        missing_in_species=sorted(ob_names - sp_names),
    )


def load_species_table() -> pd.DataFrame:
    """Convenience: raw files -> cleaned species-level table."""
    species, observations = load_raw()
    return build_species_table(species, observations)


def rng(seed: int = config.RANDOM_STATE) -> np.random.Generator:
    return np.random.default_rng(seed)
