"""Feature engineering on the species-level table.

Three families of features:

* **taxonomy** parsed from the scientific name (genus, epithet, rank,
  hybrids, name structure),
* **abundance** derived from the per-park sighting counts (per-record means,
  log totals, park-normalised scores, spread across parks, park shares),
* **text** - the free-text common names (used as TF-IDF in the models).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import obs_columns

INFRA_MARKERS = {"var.": "variety", "ssp.": "subspecies", "subsp.": "subspecies", "f.": "form"}


def parse_scientific_name(name: str) -> dict:
    tokens = str(name).split()
    genus = tokens[0] if tokens else ""
    epithet = tokens[1] if len(tokens) > 1 else ""
    is_hybrid = "x" in tokens or "×" in name or genus.startswith("×")
    rank = "species"
    for tok in tokens[2:]:
        if tok in INFRA_MARKERS:
            rank = INFRA_MARKERS[tok]
            break
    else:
        if len([t for t in tokens if t not in {"x", "×"}]) >= 3:
            rank = "subspecies"
    if epithet in {"sp.", "spp."}:
        rank = "genus_only"
    return {
        "genus": genus,
        "epithet": epithet,
        "rank": rank,
        "is_hybrid": bool(is_hybrid),
        "n_name_tokens": len(tokens),
    }


def add_taxonomy_features(df: pd.DataFrame) -> pd.DataFrame:
    parsed = pd.DataFrame([parse_scientific_name(n) for n in df["scientific_name"]], index=df.index)
    out = pd.concat([df, parsed], axis=1)
    out["genus_size"] = out.groupby("genus")["scientific_name"].transform("count")
    return out


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    names = out["common_names"].apply(lambda x: x if isinstance(x, list) else [])
    out["n_common_names"] = names.apply(len)
    out["common_names_text"] = names.apply(lambda x: " | ".join(x))
    out["has_common_name"] = out["n_common_names"] > 0
    lowered = out["common_names_text"].str.lower()
    # A few hand-crafted, interpretable flags.
    out["name_has_feral"] = lowered.str.contains("feral|domestic", regex=True)
    out["name_has_color"] = lowered.str.contains(
        r"\b(?:red|blue|black|white|gray|grey|yellow|green|golden|brown|purple|pink)\b", regex=True
    )
    out["name_has_location"] = lowered.str.contains(
        r"\b(?:american|western|eastern|northern|southern|mountain|california|alpine|desert)\b",
        regex=True,
    )
    return out


def add_abundance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Abundance features that are comparable across parks.

    Parks differ a lot in total sightings (Yellowstone sees ~3x Bryce), so raw
    counts are normalised by each park's median per-record count.
    """
    out = df.copy()
    cols = obs_columns(out)
    per_record = out[cols].div(out["n_records"], axis=0)
    park_median = per_record.median()
    rel = per_record / park_median  # 1.0 = a typical species in that park

    for c in cols:
        park = c.removeprefix("obs_")
        out[f"rel_{park}"] = rel[c]
        out[f"share_{park}"] = out[c] / out["total_obs"].replace(0, np.nan)

    out["obs_per_record"] = per_record.sum(axis=1)
    out["log_obs_per_record"] = np.log1p(out["obs_per_record"])
    out["log_total_obs"] = np.log1p(out["total_obs"])
    out["rel_mean"] = rel.mean(axis=1)
    out["rel_min"] = rel.min(axis=1)
    out["rel_max"] = rel.max(axis=1)
    out["rel_cv"] = rel.std(axis=1) / rel.mean(axis=1).replace(0, np.nan)
    out["log_rel_mean"] = np.log(rel.clip(lower=1e-3)).mean(axis=1)
    out["rarest_park"] = rel.idxmin(axis=1).str.removeprefix("obs_")
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """All feature families on top of :func:`data.build_species_table`."""
    return add_abundance_features(add_text_features(add_taxonomy_features(df)))


# Column groups used by the models -------------------------------------------
def abundance_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c.startswith(("rel_", "share_"))
        or c in {"log_obs_per_record", "log_total_obs", "log_rel_mean"}
    ]


NUMERIC_META = ["n_records", "n_common_names", "n_name_tokens", "genus_size"]
BOOLEAN_META = ["is_hybrid", "has_common_name", "name_has_feral", "name_has_color", "name_has_location"]
CATEGORICAL_META = ["category", "rank"]
