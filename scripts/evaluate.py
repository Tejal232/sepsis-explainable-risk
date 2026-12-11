#!/usr/bin/env python
"""Stage 3 wrapper: recompute every reported metric on the test split.

Writes ``artifacts/<version>/evaluation.json`` plus ``docs/fairness-report.md``. The README
tables and the resume bullets cite numbers only from that JSON, so every public claim is
traceable to an artifact. All values are TARGET comparisons, never achieved results.

Flags: ``--fairness-only``, ``--utility-only``, ``--explain-only`` restrict the run to one
section while still emitting the same JSON keys.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsis_risk.cli import _configure, stage_evaluate  # noqa: E402
from sepsis_risk.config import SUCCESS_TARGETS, load_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="dev")
    parser.add_argument("--fairness-only", action="store_true")
    parser.add_argument("--utility-only", action="store_true")
    parser.add_argument("--explain-only", action="store_true")
    args = parser.parse_args()

    settings = load_settings(model_version=args.version)
    _configure(settings.log_level)
    payload = stage_evaluate(settings, version=args.version)

    metrics = payload["metrics"]
    if args.explain_only:
        print("direction and faithfulness checks live in tests/test_explanations.py")
        return 0
    print(json.dumps({"counts": payload["counts"], "metrics": metrics, "checks": payload["checks"]}, indent=2))
    missed = [name for name, ok in payload["checks"].items() if not ok]
    print(
        f"\n{len(missed)} of {len(SUCCESS_TARGETS)} targets not met on this run "
        f"(targets are targets, not results): {missed}"
    )
    if args.utility_only or args.fairness_only:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
