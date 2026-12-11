"""FastAPI decision-support endpoint, with an AWS Lambda entry point on the same contract.

Decision support only. The service refuses to speak in diagnostic language: responses report a
calibrated probability, the operating threshold, and the physiologic drivers, and they always
carry ``role = "decision_support"`` plus a disclaimer. Nothing here orders a test or a drug.

Run locally: ``make run-api``. In Lambda the same module exposes :func:`lambda_handler`, which
routes API Gateway events through the identical scoring path so the two cannot drift.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from .calibration import CalibrationBundle, TemperatureScaler
from .config import PLAUSIBLE_RANGES, Settings, load_settings
from .features import FeaturePrep, build_feature_frame, serving_features
from .model import LogisticBaseline, PROB_FLOOR
from .shap_explain import Reason, reason_text, signed_perturbation_attribution, top_reasons

DISCLAIMER = (
    "Decision support only. This risk estimate is not a diagnosis of sepsis and must not replace "
    "clinical judgement or Sepsis-3 bedside assessment. Escalate on clinical suspicion regardless "
    "of the score."
)
ROLE = "decision_support"

__all__ = ["app", "lambda_handler", "RiskBundle", "load_bundle", "bootstrap_demo_bundle"]


# ---------------------------------------------------------------------------
# Request / response contract
# ---------------------------------------------------------------------------

try:  # FastAPI and Pydantic are optional for the offline training path.
    from pydantic import BaseModel, Field, field_validator

    _HAVE_PYDANTIC = True
except ImportError:  # pragma: no cover
    _HAVE_PYDANTIC = False
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]

    def field_validator(*args: Any, **kwargs: Any):  # type: ignore[no-redef]
        return lambda fn: fn


class Observation(BaseModel):  # type: ignore[misc]
    """One hourly observation bundle. Absent labs are omitted, not zero-filled."""

    hour: int
    heart_rate: float | None = None
    map_mmhg: float | None = None
    respiratory_rate: float | None = None
    spo2: float | None = None
    temperature_c: float | None = None
    gcs: float | None = None
    lactate: float | None = None
    creatinine: float | None = None
    bilirubin: float | None = None
    platelets: float | None = None
    wbc: float | None = None
    inr: float | None = None
    pf_ratio: float | None = None
    urine_output_ml_hr: float | None = None

    @field_validator("hour")
    @classmethod
    def _hour_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("hour must be an offset from ICU admission and cannot be negative")
        return v


class PredictRequest(BaseModel):  # type: ignore[misc]
    stay_id: str
    age: float
    sex: Literal["M", "F", "Male", "Female"]
    admission_category: str = "UNKNOWN"
    elixhauser_score: float = 0.0
    prior_icu_days: float = 0.0
    observations: list[Observation] = Field(default_factory=list)

    @field_validator("age")
    @classmethod
    def _adult(cls, v: float) -> float:
        lo, hi = PLAUSIBLE_RANGES["age"]
        if not lo <= v <= hi:
            raise ValueError(
                "this model was built for adults 18-110 years; paediatric or implausible age is a refusal"
            )
        return v


class ReasonOut(BaseModel):  # type: ignore[misc]
    column: str
    label: str
    value: float
    unit: str
    effect: float
    direction: str
    text: str


class PredictResponse(BaseModel):  # type: ignore[misc]
    stay_id: str
    role: str
    disclaimer: str
    model_version: str
    audit_id: str
    raw_risk: float
    calibrated_risk: float
    risk_band: Literal["low", "moderate", "elevated", "high"]
    threshold: float
    alert: bool
    action: str
    narrative: str
    top_reasons: list[ReasonOut]
    degraded: bool
    degraded_reasons: list[str] = Field(default_factory=list)
    latency_ms: float
    timestamp: str


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


@dataclass
class RiskBundle:
    """A versioned, self-describing scoring artifact."""

    version: str
    columns: list[str]
    prep: FeaturePrep
    model: Any
    calibrator: CalibrationBundle
    threshold: float
    horizon_hours: int
    trained_on: dict[str, Any] = field(default_factory=dict)

    @property
    def feature_columns(self) -> list[str]:
        return self.columns

    def raw_score(self, row: np.ndarray) -> float:
        return float(np.ravel(self.model.predict_proba(np.atleast_2d(row)))[0])

    def calibrated(self, raw: float) -> float:
        return float(self.calibrator.apply(np.array([raw]))[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "columns": self.columns,
            "prep": self.prep.to_dict(),
            "calibrator": self.calibrator.to_dict(),
            "threshold": self.threshold,
            "horizon_hours": self.horizon_hours,
            "trained_on": self.trained_on,
        }


def load_bundle(directory: Path | str, settings: Settings | None = None) -> RiskBundle | None:
    """Read ``bundle.json`` plus the pickled predictor from an artifact directory."""
    import joblib

    directory = Path(directory)
    meta = directory / "bundle.json"
    if not meta.exists():
        return None
    payload = json.loads(meta.read_text())
    blob = joblib.load(directory / "model.joblib")
    prep = FeaturePrep.from_dict(payload["prep"])
    calibrator = _rebuild_calibrator(payload["calibrator"])
    return RiskBundle(
        version=payload["version"],
        columns=payload["columns"],
        prep=prep,
        model=blob["model"] if isinstance(blob, dict) else blob,
        calibrator=calibrator,
        threshold=float(payload["threshold"]),
        horizon_hours=int(payload["horizon_hours"]),
        trained_on=payload.get("trained_on", {}),
    )


def _rebuild_calibrator(payload: dict[str, Any]) -> CalibrationBundle:
    """Reconstruct the fitted calibration map from its stored parameters."""
    name = payload.get("name", "identity")
    params = payload.get("params", {})

    if name == "temperature":
        scaler = TemperatureScaler(temperature=float(params.get("temperature", 1.0)))
        return CalibrationBundle(name, scaler, {"temperature": scaler.temperature})

    def identity(scores: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(scores, "float64"), PROB_FLOOR, 1 - PROB_FLOOR)

    if name == "platt":
        from .calibration import PlattScaler, logit, sigmoid

        scaler = PlattScaler(float(params.get("slope", 1.0)), float(params.get("intercept", 0.0)))
        return CalibrationBundle(name, scaler, params)

    if name == "isotonic":
        knots = payload.get("knots") or {}
        xs = np.asarray(knots.get("x", []), "float64")
        ys = np.asarray(knots.get("y", []), "float64")

        def apply(scores: np.ndarray) -> np.ndarray:
            s = np.clip(np.asarray(scores, "float64"), 0.0, 1.0)
            if xs.size < 2:
                return s
            return np.interp(s, xs, ys)

        return CalibrationBundle(name, apply, params)

    return CalibrationBundle("identity", identity, {})


def save_bundle(bundle: RiskBundle, directory: Path | str) -> Path:
    """Persist the scoring artifact pair that :func:`load_bundle` reads back."""
    import joblib

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": bundle.model, "metadata": bundle.to_dict()}, directory / "model.joblib")
    (directory / "bundle.json").write_text(json.dumps(bundle.to_dict(), indent=2, sort_keys=True))
    return directory


def bootstrap_demo_bundle(settings: Settings | None = None) -> RiskBundle:
    """Train a logistic baseline on the synthetic cohort so the API starts with no dataset.

    This exists so ``make run-api`` and the CI container produce a real response. Its scores
    carry ``model_version = "synthetic-demo"`` and the response narrative names the version, so
    nobody mistakes a plumbing demo for a validated model.
    """
    from .cohort import build_cohort, synthetic_stays, temporal_split
    from .features import split_features

    s = settings or load_settings()
    raw = synthetic_stays(s.synthetic_stays, seed=s.seed, positive_rate=s.synthetic_positive_rate)
    cohort = build_cohort(raw, s)
    splits = temporal_split(cohort.stays, s.train_fraction, s.calibration_fraction)
    frame = build_feature_frame(cohort, s)
    columns = [c for c in frame.columns if c not in ("stay_id", "subject_id", "hour", "y")]
    train, cal, _test, prep, spec = split_features(
        frame, splits.train_stays, splits.calibration_stays, splits.test_stays, s
    )
    model = LogisticBaseline(alpha=2.0).fit(train.x, train.y)
    cal_scores = model.predict_proba(cal.x)
    calibrator = TemperatureScaler().fit(cal_scores, cal.y)
    bundle = CalibrationBundle(
        "temperature",
        calibrator,
        {"temperature": calibrator.temperature},
        {},
    )
    return RiskBundle(
        version="synthetic-demo",
        columns=list(spec.columns),
        prep=prep,
        model=model,
        calibrator=bundle,
        threshold=s.alert_threshold,
        horizon_hours=s.horizon_hours,
        trained_on={"dataset": "synthetic_stays", "rows": int(len(train.x)), "note": "demo only"},
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


_BUNDLE: RiskBundle | None = None


def get_bundle(settings: Settings | None = None) -> RiskBundle:
    """Return the warm bundle, loading artifacts or bootstrapping the demo model."""
    global _BUNDLE
    if _BUNDLE is not None:
        return _BUNDLE
    s = settings or load_settings()
    loaded = load_bundle(s.artifact_path(), s) or load_bundle(s.artifact_dir / "latest", s)
    if loaded is not None:
        _BUNDLE = loaded
    elif s.allow_demo_model:
        _BUNDLE = bootstrap_demo_bundle(s)
    else:
        raise RuntimeError(
            "no model artifact found and SER_ALLOW_DEMO_MODEL is disabled; run `make pipeline` first"
        )
    return _BUNDLE


def _risk_band(p: float, tau: float) -> str:
    if p < 0.5 * tau:
        return "low"
    if p < tau:
        return "moderate"
    if p < min(1.0, tau * 2.5):
        return "elevated"
    return "high"


def _action(band: str, alert: bool) -> str:
    """Recommendation to *look*, never to treat."""
    if alert:
        return "Review this patient now: reassess Sepsis-3 criteria, cultures, and lactate trend."
    return {
        "low": "Continue routine monitoring interval.",
        "moderate": "Consider shortening the next observation interval.",
        "elevated": "Nurse re-assessment and chart review suggested.",
        "high": "Clinician review suggested.",
    }[band]


def score_request(req: PredictRequest, settings: Settings | None = None) -> dict[str, Any]:
    """Core scoring path, shared by FastAPI and the Lambda handler."""
    started = time.perf_counter()
    bundle = get_bundle(settings)
    demographics = {
        "age": req.age,
        "sex": req.sex,
        "admission_category": req.admission_category,
        "elixhauser_score": req.elixhauser_score,
        "prior_icu_days": req.prior_icu_days,
    }
    row, missing, degraded = serving_features(
        req.stay_id, demographics, [o.model_dump() if hasattr(o, "model_dump") else dict(o) for o in req.observations],
        bundle.prep,
    )
    raw = bundle.raw_score(row)
    calibrated = bundle.calibrated(raw)
    alert = bool(calibrated >= bundle.threshold) and not degraded
    band = _risk_band(calibrated, bundle.threshold)

    # The imputer emits, for each design column, the imputed value followed by its ``miss::``
    # indicator, so the served row is twice as wide as ``bundle.columns`` and interleaved. The
    # explanation background and feature names must follow that same layout: passing the 201 base
    # names against the 402-wide attribution vector let ``top_reasons`` index a feature name that
    # does not exist (IndexError) and mapped every effect to the wrong column.
    feature_names = [c for col in bundle.prep.columns for c in (col, f"miss::{col}")]
    background = np.asarray([bundle.prep.medians.get(c, 0.0) for c in feature_names], "float64")
    values = signed_perturbation_attribution(
        lambda m: np.array([bundle.raw_score(r) for r in m]), row[None, :], background, feature_names
    )
    reasons: list[Reason] = top_reasons(row[: len(feature_names)], values[0], feature_names, k=5)

    latency_ms = (time.perf_counter() - started) * 1000.0
    payload: dict[str, Any] = {
        "stay_id": req.stay_id,
        "role": ROLE,
        "disclaimer": DISCLAIMER,
        "model_version": bundle.version,
        "audit_id": uuid.uuid4().hex,
        "raw_risk": round(raw, 6),
        "calibrated_risk": round(calibrated, 6),
        "risk_band": band,
        "threshold": bundle.threshold,
        "alert": alert,
        "action": _action(band, alert),
        "narrative": reason_text(reasons),
        "top_reasons": [r.to_dict() for r in reasons],
        "degraded": degraded,
        "degraded_reasons": [f"missing_or_invalid::{c}" for c in missing[:10]],
        "latency_ms": round(latency_ms, 3),
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "horizon_hours": bundle.horizon_hours,
    }
    _record_alert(payload, settings)
    return payload


def _record_alert(payload: dict[str, Any], settings: Settings | None = None) -> None:
    """Append an audit record locally, or to SQS when configured. Never blocks the response."""
    s = settings or load_settings()
    record = {k: payload[k] for k in ("audit_id", "stay_id", "model_version", "calibrated_risk", "threshold", "alert", "degraded", "timestamp")}
    try:
        if s.sqs_queue_url:
            import boto3  # type: ignore

            boto3.client("sqs", region_name=s.aws_region).send_message(
                QueueUrl=s.sqs_queue_url, MessageBody=json.dumps(record)
            )
            return
    except Exception:
        pass  # audit delivery must never fail a clinical request; the local copy still lands
    try:
        path = Path(s.alert_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# HTTP surface
# ---------------------------------------------------------------------------

_HTTP = None
if _HAVE_PYDANTIC:
    try:
        from fastapi import FastAPI, HTTPException

        _HTTP = "fastapi"
    except ImportError:  # pragma: no cover
        _HTTP = None

if _HTTP == "fastapi":
    app = FastAPI(
        title="Sepsis Explainable Risk",
        version="0.1.0",
        description=(
            "Calibrated ICU sepsis-onset risk as clinical decision support. Not a diagnostic "
            "device; every response carries role=decision_support."
        ),
    )

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:  # pragma: no cover - network surface
        bundle = get_bundle()
        return {"status": "ok", "model_version": bundle.version, "threshold": bundle.threshold}

    @app.get("/meta")
    def meta() -> dict[str, Any]:  # pragma: no cover
        bundle = get_bundle()
        return {
            "role": ROLE,
            "disclaimer": DISCLAIMER,
            "horizon_hours": bundle.horizon_hours,
            "threshold": bundle.threshold,
            "calibration": bundle.calibrator.name,
            "calibration_params": bundle.calibrator.params,
            "trained_on": bundle.trained_on,
            "n_features": len(bundle.columns),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> Any:  # pragma: no cover
        try:
            return score_request(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/predict/batch")
    def predict_batch(requests: list[PredictRequest]) -> list[dict[str, Any]]:  # pragma: no cover
        return [score_request(r) for r in requests[:64]]

    @app.get("/report")
    def report() -> dict[str, Any]:  # pragma: no cover
        s = load_settings()
        path = s.artifact_path() / "evaluation.json"
        if not path.exists():
            return {"available": False, "hint": "run `make pipeline`"}
        return json.loads(path.read_text())

else:  # pragma: no cover - training-only environment without FastAPI
    app = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# AWS Lambda
# ---------------------------------------------------------------------------


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """API Gateway proxy handler with the same contract as :func:`score_request`.

    Kept intentionally small: routing, validation, and error mapping only, so the HTTP and
    Lambda paths cannot diverge in scoring behaviour.
    """
    path = (event.get("path") or "/").rstrip("/")
    try:
        if event.get("httpMethod") == "GET" or path in ("", "/healthz"):
            bundle = get_bundle()
            return _http(200, {"status": "ok", "model_version": bundle.version, "threshold": bundle.threshold})
        body = event.get("body") or "{}"
        payload = json.loads(body) if isinstance(body, str) else body
        if path.endswith("/batch"):
            items = payload if isinstance(payload, list) else payload.get("requests", [])
            return _http(200, [score_request(PredictRequest(**item)) for item in items[:64]])
        if _HAVE_PYDANTIC:
            request = PredictRequest(**payload)
        else:  # pragma: no cover
            request = payload  # type: ignore[assignment]
        return _http(200, score_request(request))
    except (ValueError, TypeError) as exc:
        return _http(422, {"error": str(exc), "role": ROLE, "disclaimer": DISCLAIMER})
    except Exception as exc:  # pragma: no cover - defensive
        return _http(500, {"error": f"internal_error: {exc}", "role": ROLE, "disclaimer": DISCLAIMER})


def _http(status: int, body: Any) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body, default=str),
    }


def warm() -> None:
    """Lambda warm-start hook: build the bundle during initialization, not on first request."""
    get_bundle()
