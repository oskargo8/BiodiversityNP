"""Project-wide constants and paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SPECIES_FILE = DATA_RAW / "species_info.csv"
OBSERVATIONS_FILE = DATA_RAW / "observations.csv"

RANDOM_STATE = 42

NO_INTERVENTION = "No Intervention"

# Ordered from "no concern" to "highest risk". "In Recovery" sits between
# "Species of Concern" and "Threatened": it was listed once and is improving.
STATUS_ORDER = [
    NO_INTERVENTION,
    "Species of Concern",
    "In Recovery",
    "Threatened",
    "Endangered",
]
# Ordinal risk score used by the risk model / for resolving conflicts.
STATUS_RISK = {s: i for i, s in enumerate(STATUS_ORDER)}

PARKS = [
    "Bryce National Park",
    "Great Smoky Mountains National Park",
    "Yellowstone National Park",
    "Yosemite National Park",
]
PARK_SHORT = {
    "Bryce National Park": "Bryce",
    "Great Smoky Mountains National Park": "Great Smoky",
    "Yellowstone National Park": "Yellowstone",
    "Yosemite National Park": "Yosemite",
}

CATEGORIES = [
    "Amphibian",
    "Bird",
    "Fish",
    "Mammal",
    "Nonvascular Plant",
    "Reptile",
    "Vascular Plant",
]
