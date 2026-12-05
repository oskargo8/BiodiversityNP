#!/usr/bin/env python
"""Run the full analysis: statistics, diversity, ML models, figures, report.

Usage:
    python scripts/run_pipeline.py            # full run (~3-4 min)
    python scripts/run_pipeline.py --quick    # fewer bootstrap replicates
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biodiversity import config, report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=config.REPORTS, help="output directory")
    parser.add_argument("--quick", action="store_true", help="fewer bootstrap replicates")
    args = parser.parse_args()
    report.run(args.out, quick=args.quick)


if __name__ == "__main__":
    main()
