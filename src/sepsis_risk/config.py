"""Runtime configuration, the feature contract, and the leakage blacklist.

Everything numeric that the README cites as a *target* lives here rather than being
scattered through the code, so the pass/fail gates in `evaluate.py` are auditable.
Nothing in this module reads clinical data.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Feature contract
# ---------------------------------------------------------------------------

#: Point-in-time physiologic observations available at hour ``t``.
VITAL_COLUMNS: tuple[str, ...] = (
    "heart_rate",
    "map_mmhg",
    "respiratory_rate",
    "spo2",
    "temperature_c",
    "gcs",
)

#: Laboratory values, last-observation-carried-forward with a bounded window.
LAB_COLUMNS: tuple[str, ...] = (
    "lactate",
    "creatinine",
    "bilirubin",
    "platelets",
    "wbc",
    "inr",
    "pf_ratio",
    "urine_output_ml_hr",
)

#: Organ-support variables. These are *treatment proxies*: they are ordered because a
#: clinician already suspected deterioration, so they are excluded from the default
#: feature set and only enabled for the leakage ablation in `features.build_features`.
SUPPORT_COLUMNS: tuple[str, ...] = (
    "ventilated",
    "vasopressor_equiv",
    "fluid_balance_ml",
)

#: Known before ICU admission, therefore safe at every ``t``.
STATIC_COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "admission_category",
    "elixhauser_score",
    "prior_icu_days",
)

SOFA_COMPONENTS: tuple[str, ...] = (
    "sofa_respiration",
    "sofa_coagulation",
    "sofa_liver",
    "sofa_cardiovascular",
    "sofa_cns",
    "sofa_renal",
)
SOFA_TOTAL = "sofa_total"

#: Columns that must never appear in a feature matrix. `tests/test_split_leakage.py`
#: asserts this holds; the check is the reason this list is a constant and not a comment.
LEAKAGE_BLACKLIST: frozenset[str] = frozenset(
    {
        "t_sep",
        "t_sep_hour",
        "sepsis_onset_hour",
        "suspected_infection_time",
        "culture_order_hour",
        "antibiotic_start_hour",
        "antibiotic_administered",
        "y",
        "label",
        "target",
        "days_to_sepsis",
        "alert_fired",
        "alert_displayed",
        "exposure_flag",
        "sofa_baseline",
        "sofa_max_after_onset",
        "race_category",  # evaluation key only, never a model input
        "age_band",
        "first_icu_stay",
    }
)

#: Attributes used to *audit* the model. They are joined onto the evaluation frame and
#: stripped from the training frame.
DEFAULT_PROTECTED_ATTRS: tuple[str, ...] = (
    "race_category",
    "sex",
    "age_band",
    "admission_category",
    "first_icu_stay",
)

#: Physiologic plausibility limits used by the API to refuse impossible payloads rather
#: than silently score them. Out-of-range input is a data-quality incident, not a prediction.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "age": (18.0, 110.0),
    "heart_rate": (15.0, 240.0),
    "map_mmhg": (10.0, 200.0),
    "respiratory_rate": (4.0, 80.0),
    "spo2": (40.0, 100.0),
    "temperature_c": (20.0, 45.0),
    "gcs": (3.0, 15.0),
    "lactate": (0.1, 40.0),
    "creatinine": (0.1, 20.0),
    "bilirubin": (0.05, 60.0),
    "platelets": (1.0, 1500.0),
    "wbc": (0.1, 200.0),
    "inr": (0.5, 15.0),
    "pf_ratio": (30.0, 700.0),
    "urine_output_ml_hr": (0.0, 2000.0),
}

# ---------------------------------------------------------------------------
# Success targets. These are TARGETS, not achieved results.
# ---------------------------------------------------------------------------

#: ``name -> (target value, comparison)``.  ``ge`` means the target is a floor.
SUCCESS_TARGETS: dict[str, tuple[float, str]] = {
    "auroc": (0.85, "ge"),
    "auprc": (0.40, "ge"),
    "auprc_prevalence_multiple": (1.5, "ge"),
    "brier": (0.06, "le"),
    "calibration_slope": (0.90, "ge"),
    "calibration_slope_upper": (1.10, "le"),
    "abs_calibration_intercept": (0.05, "le"),
    "expected_calibration_error": (0.03, "le"),
    "alerts_per_100_bed_days": (8.0, "le"),
    "sensitivity_with_lead_time": (0.60, "ge"),
    "median_lead_time_hours": (3.0, "ge"),
    "max_subgroup_auroc_gap": (0.05, "le"),
    "max_subgroup_mean_risk_gap": (0.03, "le"),
}

#: Clinical review window used when reporting sensitivity "with adequate lead time".
MIN_ACTIONABLE_LEAD_HOURS = 2.0

#: Default grid for the decision-curve / alert-burden threshold sweep.
#:
#: It reaches 0.95 on purpose. At a 1-2% row-level prevalence the alert-burden budget can only be
#: met at a high threshold, so a grid that stops at 0.4 makes "no usable operating point" look like
#: a modelling failure instead of a grid that never visited the region where the budget holds.
THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.01 * i, 2) for i in range(1, 96))


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        return float(raw) if raw else default
    except ValueError:  # pragma: no cover - defensive against a malformed .env
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name) or default).expanduser()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration, populated from the environment."""

    dataset: str = "synthetic"
    horizon_hours: int = 6
    secondary_horizons: tuple[int, ...] = (12, 24)
    lead_buffer_hours: int = 1
    min_los_hours: int = 6
    max_los_hours: int = 720
    alert_threshold: float = 0.10
    max_alerts_per_100_bed_days: float = 8.0
    seed: int = 20261210
    include_treatment_proxies: bool = False
    carry_forward_limit_hours: int = 24

    train_fraction: float = 0.70
    calibration_fraction: float = 0.10

    data_dir: Path = Path("./data")
    raw_dir: Path = Path("./data/raw")
    processed_dir: Path = Path("./data/processed")
    artifact_dir: Path = Path("./artifacts")
    alert_log_path: Path = Path("./data/alerts.jsonl")

    model_version: str = "dev"
    allow_demo_model: bool = True
    log_level: str = "INFO"
    protected_attrs: tuple[str, ...] = DEFAULT_PROTECTED_ATTRS

    # Cohort sizing for the synthetic generator, used by tests and CI.
    synthetic_stays: int = 600
    synthetic_positive_rate: float = 0.18

    # Cloud-only knobs; empty means "stay local", which is the $0 default.
    aws_region: str = "us-east-1"
    s3_bucket: str = ""
    sqs_queue_url: str = ""
    dynamo_table: str = ""

    @classmethod
    def from_env(cls, **overrides: Any) -> "Settings":
        """Build settings from ``.env``-style variables, then apply explicit overrides."""
        base = cls(
            dataset=os.getenv("SER_DATASET", "synthetic"),
            horizon_hours=_env_int("SER_HORIZON_HOURS", 6),
            lead_buffer_hours=_env_int("SER_LEAD_BUFFER_HOURS", 1),
            min_los_hours=_env_int("SER_MIN_LOS_HOURS", 6),
            alert_threshold=_env_float("SER_ALERT_THRESHOLD", 0.10),
            max_alerts_per_100_bed_days=_env_float("SER_MAX_ALERTS_PER_100_BED_DAYS", 8.0),
            seed=_env_int("SER_SEED", 20261210),
            include_treatment_proxies=_env_bool("SER_INCLUDE_TREATMENT_PROXIES", False),
            data_dir=_env_path("SER_DATA_DIR", "./data"),
            raw_dir=_env_path("SER_RAW_DIR", "./data/raw"),
            processed_dir=_env_path("SER_PROCESSED_DIR", "./data/processed"),
            artifact_dir=_env_path("SER_ARTIFACT_DIR", "./artifacts"),
            alert_log_path=_env_path("SER_ALERT_LOG", "./data/alerts.jsonl"),
            model_version=os.getenv("SER_MODEL_VERSION", "dev"),
            allow_demo_model=_env_bool("SER_ALLOW_DEMO_MODEL", True),
            log_level=os.getenv("SER_LOG_LEVEL", "INFO"),
            aws_region=os.getenv("AWS_REGION", "us-east-1"),
            s3_bucket=os.getenv("SER_S3_BUCKET", ""),
            dynamo_table=os.getenv("SER_DYNAMO_ALERT_TABLE", ""),
        )
        attrs = _env_csv("SER_PROTECTED_ATTRS")
        if attrs:
            base = replace(base, protected_attrs=attrs)
        if not overrides:
            return base
        return replace(base, **overrides)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Feature families enabled by the current configuration."""
        families: list[list[str]] = [list(STATIC_COLUMNS), list(VITAL_COLUMNS), list(LAB_COLUMNS)]
        if self.include_treatment_proxies:
            families.append(list(SUPPORT_COLUMNS))
        return tuple(c for fam in families for c in fam)

    def artifact_path(self, version: str | None = None) -> Path:
        return self.artifact_dir / (version or self.model_version)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in ("data_dir", "raw_dir", "processed_dir", "artifact_dir", "alert_log_path"):
            out[key] = str(out[key])
        return out


def _env_csv(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def load_settings(**overrides: Any) -> Settings:
    """Try ``.env`` first, then read environment-derived settings."""
    try:  # optional dependency at runtime; absent in the slim Lambda image
        from dotenv import load_dotenv

        env_file = Path(__file__).resolve().parents[2] / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)
    except ImportError:  # pragma: no cover - dotenv is declared but not imported by core
        pass
    return Settings.from_env(**overrides)


@dataclass
class FeatureSpec:
    """Ordered description of the design matrix, persisted next to the model."""

    columns: list[str] = field(default_factory=list)
    family: dict[str, str] = field(default_factory=dict)

    def index_of(self, column: str) -> int:
        return self.columns.index(column)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.columns)
