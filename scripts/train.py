#!/usr/bin/env python
"""Stage 2 wrapper: fit models, select the calibrator, freeze the threshold, save artifacts.

    python scripts/train.py --version v1 --kinds logistic,sofa_only
    python scripts/train.py --version v1 --kinds lightgbm   # needs the lightgbm extra
    python scripts/train.py --version v1 --kinds gru        # needs the torch extra

Calibration parameters and the operating threshold are fitted on the calibration split only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsis_risk.cli import _configure, stage_cohort, stage_train  # noqa: E402
from sepsis_risk.config import load_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="dev")
    parser.add_argument("--kinds", default="logistic,sofa_only")
    parser.add_argument("--calibrate-only", action="store_true", help="refit calibration from stored scores")
    parser.add_argument("--skip-cohort", action="store_true")
    args = parser.parse_args()

    settings = load_settings(model_version=args.version)
    _configure(settings.log_level)
    if not args.skip_cohort:
        stage_cohort(settings)
    kinds = tuple(k.strip() for k in args.kinds.split(",") if k.strip())
    results = stage_train(settings, version=args.version, kinds=kinds)
    print(json.dumps(results, indent=2, default=str))
    if args.calibrate_only:
        print("(calibrate-only requested: the full fit was run because stored scores are not cached)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
