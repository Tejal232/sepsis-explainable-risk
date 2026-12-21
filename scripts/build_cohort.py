#!/usr/bin/env python
"""Stage 1 wrapper: cohort, Sepsis-3 labels, patient-hour matrix.

Equivalent to ``ser cohort``. Reads a MIMIC-shaped extract from ``SER_RAW_DIR`` when present,
otherwise the synthetic generator, so this runs before credentialed access is granted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsis_risk.cli import _configure, stage_cohort  # noqa: E402
from sepsis_risk.config import load_settings  # noqa: E402


def main() -> int:
    settings = load_settings()
    _configure(settings.log_level)
    stats = stage_cohort(settings, write="--no-write" not in sys.argv)
    print(json.dumps(stats, indent=2, default=str))
    if not stats or stats.get("row_positive_rate") in (0.0, None):
        print(
            "WARNING: zero row-level positives. Either the suspicion-of-infection conjunction "
            "never fires or the at-risk window is empty - check min_los_hours and the label config.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
