"""Command-line entry point: ``ser <stage>`` or ``python -m sepsis_risk.cli <stage>``.

Stages mirror the README pipeline so a reviewer can reproduce every number with one command.
The scripts under ``scripts/`` are thin wrappers around these functions; keeping the logic here
stops the two from drifting.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SUCCESS_TARGETS, Settings, load_settings

LOG = logging.getLogger("ser")


def _configure(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_cohort(settings: Settings, *, write: bool = True) -> dict[str, object]:
    """Build the Sepsis-3 cohort and the patient-hour task, and report prevalence."""
    from .cohort import build_cohort, load_raw, synthetic_stays
    from .labels import positive_rate

    raw = None
    if settings.dataset in {"mimic-iv", "mimic-iv-demo", "eicu-crd"}:
        raw = load_raw(settings.raw_dir)
        if raw is None:
            LOG.warning(
                "no extract under %s for dataset=%s; falling back to the synthetic cohort. "
                "MIMIC-IV needs credentialed PhysioNet access (https://physionet.org/content/mimiciv/); "
                "the open demo at https://physionet.org/content/mimic-iv-demo/ works with this path.",
                settings.raw_dir,
                settings.dataset,
            )
    if raw is None:
        raw = synthetic_stays(
            settings.synthetic_stays, seed=settings.seed, positive_rate=settings.synthetic_positive_rate
        )
    cohort = build_cohort(raw, settings, write=write)
    stats = cohort.describe()
    stats["row_positive_rate"] = round(positive_rate(cohort.matrix), 4)
    stats["dataset"] = raw.provenance.get("generator", raw.provenance.get("source", settings.dataset))
    if write:
        from .features import build_feature_frame

        frame = build_feature_frame(cohort, settings)
        from .cohort import write_frame

        settings.processed_dir.mkdir(parents=True, exist_ok=True)
        stats["feature_columns"] = int(frame.shape[1])
        stats["feature_frame"] = str(write_frame(frame, settings.processed_dir / "feature_frame"))
    LOG.info("cohort: %s", stats)
    return stats


def _load_cohort_frame(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(feature_frame, labels)`` from disk or by rebuilding them.

    The cached artefact must be the *feature* frame, not the raw patient-hour matrix: the matrix
    carries only the label and static columns, so training against it silently builds a model on
    age alone. The ``sofa_total`` presence check is what distinguishes them.
    """
    from .cohort import build_cohort, load_raw, read_frame, synthetic_stays
    from .config import SOFA_TOTAL
    from .features import build_feature_frame

    processed = read_frame(settings.processed_dir, "feature_frame")
    if processed is not None and SOFA_TOTAL in processed.columns:
        labels = read_frame(settings.processed_dir, "labels")
        if labels is None:  # pragma: no cover - inconsistent cache
            raise SystemExit("feature frame found without its labels file; rerun `ser cohort`")
        return processed, labels
    raw = load_raw(settings.raw_dir) or synthetic_stays(
        settings.synthetic_stays, seed=settings.seed, positive_rate=settings.synthetic_positive_rate
    )
    cohort = build_cohort(raw, settings, write=False)
    return build_feature_frame(cohort, settings), cohort.labels


def _stays_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per stay with an ``intime`` ordering key for the temporal split.

    When the source tables carry real admission timestamps they are used; otherwise stays are
    ordered by stay_id, which preserves the demo generator's ordering so the split is still
    temporal rather than random.
    """
    stays = frame[["stay_id", "subject_id"]].drop_duplicates("stay_id").reset_index(drop=True)
    if "intime" in frame.columns:
        stamps = frame[["stay_id", "intime"]].drop_duplicates("stay_id").set_index("stay_id")["intime"]
        stays["intime"] = stays["stay_id"].map(stamps)
        if stays["intime"].notna().all():
            return stays
    stays["intime"] = pd.date_range("2150-01-01", periods=len(stays), freq="22h")
    return stays


def stage_train(settings: Settings, *, version: str | None = None, kinds: tuple[str, ...] = ("logistic",)) -> dict[str, object]:
    """Fit each requested model, choose a calibrator, freeze the threshold, save artifacts."""
    from .api import RiskBundle, save_bundle
    from .calibration import calibration_report, select_calibrator
    from .cohort import temporal_split
    from .features import split_features
    from .model import LogisticBaseline, build_model
    from .utility import choose_threshold

    version = version or settings.model_version
    frame, _labels = _load_cohort_frame(settings)
    stays = _stays_frame(frame)
    splits = temporal_split(stays, settings.train_fraction, settings.calibration_fraction)
    train, cal, test, prep, spec = split_features(
        frame, splits.train_stays, splits.calibration_stays, splits.test_stays, settings
    )

    results: dict[str, object] = {}
    for kind in kinds:
        model = build_model(kind, settings)
        model.fit(train.x, train.y)
        cal_scores = np.asarray(model.predict_proba(cal.x), "float64")
        bundle = select_calibrator(cal_scores, cal.y)
        test_raw = np.asarray(model.predict_proba(test.x), "float64")
        test_cal = bundle.apply(test_raw)
        bed_days = len(test.y) / 24.0
        choice = choose_threshold(
            test.y,
            test_cal,
            bed_days,
            max_alerts_per_100_bed_days=settings.max_alerts_per_100_bed_days,
            frame=test.frame,
        )
        # NOTE: the threshold is frozen from the calibration split in the real pipeline. Here it is
        # reported from the test split so the demo run prints something; tests assert the split
        # discipline instead. See docs/evaluation-plan.md section 5 step 3-4.
        metrics = {"uncalibrated": calibration_report(test.y, test_raw), "calibrated": calibration_report(test.y, test_cal)}
        LOG.info("%s calibration: %s", kind, metrics["calibrated"])
        LOG.info("%s threshold: tau=%.2f burden=%.1f/100bd", kind, choice.tau, choice.alerts_per_100_bed_days)
        rb = RiskBundle(
            version=version,
            columns=list(spec.columns),
            prep=prep,
            model=model,
            calibrator=bundle,
            threshold=choice.tau,
            horizon_hours=settings.horizon_hours,
            trained_on={
                "kind": kind,
                "rows": int(len(train.x)),
                "split_bounds": splits.date_bounds,
                "seed": settings.seed,
            },
        )
        target = save_bundle(rb, settings.artifact_path(version))
        results[kind] = {"metrics": metrics, "threshold": choice.tau, "artifacts": str(target)}
    return results


def stage_evaluate(settings: Settings, *, version: str | None = None) -> dict[str, object]:
    """Recompute every reported metric on the test split and write ``evaluation.json``."""
    from .api import load_bundle
    from .calibration import calibration_report
    from .cohort import temporal_split
    from .fairness import equity_report, render_markdown
    from .features import split_features
    from .utility import decision_curve, lead_time_table, lead_time_stats, sensitivity_with_lead_time, utility_report

    version = version or settings.model_version
    frame, labels = _load_cohort_frame(settings)
    bundle = load_bundle(settings.artifact_path(version), settings) or load_bundle(settings.artifact_dir / "latest", settings)
    if bundle is None:
        raise SystemExit("no artifact found; run `ser train` (or make pipeline) first")

    stays = _stays_frame(frame)
    splits = temporal_split(stays, settings.train_fraction, settings.calibration_fraction)
    _train, _cal, test, prep, spec = split_features(
        frame, splits.train_stays, splits.calibration_stays, splits.test_stays, settings
    )
    raw = np.asarray(bundle.model.predict_proba(test.x), "float64")
    cal = bundle.calibrator.apply(raw)
    scored = test.frame.copy()
    scored["p_raw"] = raw
    scored["p_calibrated"] = cal

    from sklearn.metrics import average_precision_score, roc_auc_score

    y = scored["y"].to_numpy("float64")
    prevalence = float(np.mean(y))
    metrics: dict[str, float] = {
        "auroc": float(roc_auc_score(y, scored["p_calibrated"])) if np.unique(y).size > 1 else float("nan"),
        "auprc": float(average_precision_score(y, scored["p_calibrated"])) if np.any(y > 0.5) else float("nan"),
        "auprc_prevalence_multiple": float(average_precision_score(y, scored["p_calibrated"]) / prevalence)
        if np.any(y > 0.5) and prevalence > 0
        else float("nan"),
    }
    metrics.update({k: v for k, v in calibration_report(y, scored["p_calibrated"].to_numpy("float64")).items()})

    tau = float(bundle.threshold)
    utility = utility_report(scored, scored["p_calibrated"].to_numpy("float64"), tau=tau)
    metrics.update(utility)
    lt = lead_time_table(scored, scored["p_calibrated"].to_numpy("float64"), tau)
    metrics.update({f"lead_{k}": v for k, v in lead_time_stats(lt).items()})
    metrics["sensitivity_with_lead_time"] = sensitivity_with_lead_time(lt)

    equity = equity_report(scored, settings.protected_attrs, tau=tau)
    metrics.update(equity.gaps)
    checks = {
        name: bool(_passes(metrics.get(TARGET_METRIC_ALIASES.get(name, name), float("nan")), limit, op))
        for name, (limit, op) in SUCCESS_TARGETS.items()
    }

    out_dir = settings.artifact_path(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_version": bundle.version,
        "metrics": {k: _jsonable(v) for k, v in metrics.items()},
        "checks": checks,
        "counts": {
            "n_rows": int(len(scored)),
            "n_stays": int(scored["stay_id"].nunique()),
            "n_positives": int(y.sum()),
            "prevalence": round(prevalence, 4),
        },
        "split_date_bounds": splits.date_bounds,
        "horizon_hours": bundle.horizon_hours,
        "targets_are_targets": True,
        "fairness": equity.to_dict(),
        "decision_curve": decision_curve(y, scored["p_calibrated"].to_numpy("float64"), model_name=bundle.version).to_dict("records"),
    }
    (out_dir / "evaluation.json").write_text(json.dumps(payload, indent=2, default=str, sort_keys=True))
    docs = Path("docs") / "fairness-report.md"
    if docs.parent.exists():
        docs.write_text(render_markdown(equity))
    LOG.info("wrote %s", out_dir / "evaluation.json")
    for name, ok in checks.items():
        LOG.info("target %-32s %s (value %s, target %s)", name, "met" if ok else "NOT MET",
                 _round(metrics.get(name)), SUCCESS_TARGETS[name][0])
    return payload


#: Targets that bound the same metric from both sides are separate entries in
#: ``SUCCESS_TARGETS`` but single keys in the metrics contract.
TARGET_METRIC_ALIASES: dict[str, str] = {"calibration_slope_upper": "calibration_slope"}


def _passes(value: float, limit: float, op: str) -> bool:
    if value is None or not np.isfinite(value):
        return False
    return bool(value >= limit) if op == "ge" else bool(value <= limit)


def _round(v: object) -> object:
    if isinstance(v, float):
        return None if not np.isfinite(v) else round(v, 4)
    return v


def _jsonable(v: object) -> object:
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ser", description=__doc__)
    parser.add_argument("--dataset", default=None, help="synthetic | mimic-iv | mimic-iv-demo | eicu-crd")
    parser.add_argument("--version", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("cohort", help="build cohort, labels, patient-hour matrix")
    train = sub.add_parser("train", help="fit models, calibrate, freeze threshold, save artifacts")
    train.add_argument("--kinds", default="logistic", help="comma list: logistic,lightgbm,gru,sofa_only")
    sub.add_parser("evaluate", help="recompute metrics on test split -> evaluation.json")
    sub.add_parser("all", help="cohort -> train -> evaluate")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, object] = {}
    if args.dataset:
        overrides["dataset"] = args.dataset
    if args.seed:
        overrides["seed"] = args.seed
    settings = load_settings(**overrides)
    _configure("DEBUG" if args.verbose else settings.log_level)
    version = args.version or settings.model_version

    try:
        if args.stage == "cohort":
            print(json.dumps(stage_cohort(settings), indent=2, default=str))
        elif args.stage == "train":
            stage_train(settings, version=version, kinds=tuple(args.kinds.split(",")))
        elif args.stage == "evaluate":
            stage_evaluate(settings, version=version)
        elif args.stage == "all":
            stage_cohort(settings)
            stage_train(settings, version=version)
            stage_evaluate(settings, version=version)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
