"""Cohort construction plus a synthetic MIMIC-shaped generator.

Two responsibilities:

1. :func:`build_cohort` turns raw tables into the analytic cohort (adults, first eligible
   stay, minimum length of stay) and into Sepsis-3 labels, by delegating the definition to
   :mod:`sepsis_risk.labels`.
2. :func:`synthetic_stays` generates a *schema-compatible* synthetic cohort with a real
   prodrome signal. It exists so the whole pipeline, the test suite, and CI run without
   credentialed data, and so the leakage guards can be exercised against data shaped like
   MIMIC-IV rather than against toy frames.

The synthetic cohort is **not** a clinical dataset and no clinical claim may be made from
its numbers. It is a plumbing test with realistic column names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import LAB_COLUMNS, Settings, VITAL_COLUMNS
from .labels import LabelConfig, build_sepsis3_labels, make_patient_hour_matrix

HOUR_COLS: tuple[str, ...] = VITAL_COLUMNS + LAB_COLUMNS + ("vasopressor_equiv", "ventilated")
PRE_ICU_HOURS = 24


@dataclass
class RawTables:
    """Minimal MIMIC-shaped input set consumed by the cohort and label builders."""

    stays: pd.DataFrame
    hourly: pd.DataFrame
    cultures: pd.DataFrame
    antibiotics: pd.DataFrame
    provenance: dict[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "stays": int(len(self.stays)),
            "hourly_rows": int(len(self.hourly)),
            "culture_events": int(len(self.cultures)),
            "antibiotic_events": int(len(self.antibiotics)),
            **self.provenance,
        }


@dataclass
class CohortResult:
    """Everything downstream stages need, kept together so versions travel as a unit."""

    stays: pd.DataFrame
    labels: pd.DataFrame
    hourly: pd.DataFrame
    matrix: pd.DataFrame
    positive_rate: float
    stay_positive_rate: float

    def describe(self) -> dict[str, float | int]:
        return {
            "stays": int(len(self.stays)),
            "patients": int(self.stays["subject_id"].nunique()),
            "patient_hours": int(len(self.matrix)),
            "row_positive_rate": round(float(self.positive_rate), 4),
            "stay_sepsis_rate": round(float(self.stay_positive_rate), 4),
        }


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------


def synthetic_stays(
    n_stays: int = 600,
    *,
    seed: int = 20261210,
    positive_rate: float = 0.22,
    chronic_rate: float = 0.10,
    false_suspicion_rate: float = 0.30,
    min_los: int = 30,
    max_los: int = 220,
) -> RawTables:
    """Generate a schema-compatible synthetic ICU cohort with a learnable prodrome.

    Trajectories: healthy stays wander around baseline; septic stays ramp through a 12-hour
    prodrome into organ dysfunction; chronic stays sit at an elevated but *stable* SOFA, which
    exercises the "increase over baseline" rule rather than an absolute threshold; false
    suspicion stays get cultures without organ dysfunction.
    """
    rng = np.random.default_rng(seed)
    stays_rows: list[dict[str, object]] = []
    hourly_rows: list[pd.DataFrame] = []
    culture_rows: list[dict[str, object]] = []
    abx_rows: list[dict[str, object]] = []

    start = pd.Timestamp("2150-01-01")
    for i in range(n_stays):
        stay_id = f"S{i:05d}"
        subject_id = f"P{i:05d}"
        los = int(rng.integers(min_los, max_los))
        septic = rng.random() < positive_rate
        chronic = (not septic) and rng.random() < chronic_rate
        severity = float(rng.uniform(0.5, 1.3))
        # Hidden generator truth. Only labels.build_sepsis3_labels is allowed to define the
        # model's positive class; this value is deliberately not exported into the frames.
        t_true = float(rng.integers(14, max(15, los - 12))) if septic else np.nan
        prodrome = 12.0

        hours = np.arange(-PRE_ICU_HOURS, los + 1, dtype="float64")
        progress = np.zeros_like(hours)
        post = np.zeros_like(hours)
        if septic:
            progress = np.clip((hours - (t_true - prodrome)) / prodrome, 0.0, 1.0)
            post = np.clip((hours - t_true) / prodrome, 0.0, 1.0)
        noise = lambda scale: rng.normal(0.0, scale, size=hours.shape)  # noqa: E731

        chronic_bili = float(rng.uniform(1.4, 3.0)) if chronic else 0.0
        chronic_plt = float(rng.uniform(95, 145)) if chronic else 0.0

        frame = pd.DataFrame(
            {
                "stay_id": stay_id,
                "hour": hours,
                "heart_rate": 80 + 46 * severity * (0.55 * progress + 0.65 * post) + noise(4.0),
                "map_mmhg": 83 - 26 * severity * (0.50 * progress + 0.75 * post) + noise(3.5),
                "respiratory_rate": 16 + 11 * severity * (0.6 * progress + 0.5 * post) + noise(1.6),
                "spo2": 97 - 6.5 * severity * (0.5 * progress + 0.6 * post) + noise(0.9),
                "temperature_c": 36.8 + 1.7 * severity * (0.5 * progress + 0.5 * post) + noise(0.25),
                "gcs": np.round(15 - 5 * severity * post - (0.5 * progress)).clip(3, 15),
                "lactate": (1.15 + 4.4 * severity * (0.55 * progress + 0.6 * post) + noise(0.25)).clip(0.2),
                "creatinine": (0.9 + 2.6 * severity * (0.35 * progress + 0.75 * post) + noise(0.12)).clip(0.1),
                "bilirubin": (chronic_bili + 0.55 + 3.1 * severity * post + noise(0.12)).clip(0.05),
                "platelets": np.maximum(
                    (chronic_plt + 230 - 150 * severity * post - 30 * severity * progress + noise(12)), 5
                ),
                "wbc": (7.5 + 12 * severity * (0.45 * progress + 0.5 * post) + noise(1.1)).clip(0.2),
                "inr": (1.05 + 1.6 * severity * post + noise(0.07)).clip(0.6),
                "pf_ratio": np.maximum(430 - 300 * severity * (0.55 * progress + 0.6 * post) + noise(18), 40),
                "urine_output_ml_hr": np.maximum(
                    120 - 62 * severity * (0.20 * progress + 0.85 * post) + noise(7), 1
                ),
                "vasopressor_equiv": np.where(post > 0.35, 0.04 + 0.18 * severity * post, 0.0),
                "ventilated": (post > 0.45).astype("int64"),
            }
        )
        # Labs are drawn every 4 hours, so carry-forward and missingness indicators matter.
        lab_mask = (frame["hour"].to_numpy() % 4) != 0
        frame.loc[lab_mask, list(LAB_COLUMNS)] = np.nan

        hourly_rows.append(frame)

        if septic:
            culture_rows.append({"stay_id": stay_id, "hour": float(t_true - rng.uniform(2, 9))})
            abx_rows.append({"stay_id": stay_id, "hour": float(t_true - rng.uniform(0, 4))})
            abx_rows.append({"stay_id": stay_id, "hour": float(t_true + rng.uniform(1, 6))})
        elif rng.random() < false_suspicion_rate:
            culture_rows.append({"stay_id": stay_id, "hour": float(rng.uniform(2, max(3, los - 2)))})
            if rng.random() < 0.4:
                abx_rows.append({"stay_id": stay_id, "hour": float(rng.uniform(2, max(3, los - 2)))})

        age = float(rng.integers(30, 92))
        stays_rows.append(
            {
                "stay_id": stay_id,
                "subject_id": subject_id,
                "los_hours": float(los),
                "intime": start + pd.Timedelta(days=0.92 * i),
                "age": age,
                "sex": "M" if rng.random() < 0.56 else "F",
                "race_category": str(rng.choice(["White", "Black", "Hispanic", "Asian", "Other"])),
                "admission_category": str(
                    rng.choice(["MEDICAL", "SURGICAL", "CARDIAC", "EMERGENCY"], p=[0.45, 0.25, 0.15, 0.15])
                ),
                "elixhauser_score": float(rng.integers(0, 9)),
                "prior_icu_days": float(rng.integers(0, 6)) if rng.random() < 0.2 else 0.0,
                "is_minor": age < 18,
            }
        )

    return RawTables(
        stays=pd.DataFrame(stays_rows),
        hourly=pd.concat(hourly_rows, ignore_index=True),
        cultures=pd.DataFrame(culture_rows or [{"stay_id": "", "hour": np.nan}]).dropna(),
        antibiotics=pd.DataFrame(abx_rows or [{"stay_id": "", "hour": np.nan}]).dropna(),
        provenance={"generator": "synthetic_stays", "seed": str(seed)},
    )


# ---------------------------------------------------------------------------
# Cohort assembly
# ---------------------------------------------------------------------------


def load_raw(directory: Path | str) -> RawTables | None:
    """Load a previously exported MIMIC-shaped extract from Parquet or CSV.

    Expects ``stays``, ``hourly``, ``cultures``, ``antibiotics`` files. Returns ``None`` when
    the directory is absent so callers can fall back to the synthetic generator explicitly
    instead of silently training on nothing.
    """
    directory = Path(directory)
    if not directory.exists():
        return None
    frames: dict[str, pd.DataFrame] = {}
    for name in ("stays", "hourly", "cultures", "antibiotics"):
        for suffix in (".parquet", ".csv", ".csv.gz"):
            candidate = directory / f"{name}{suffix}"
            if candidate.exists():
                frames[name] = (
                    pd.read_parquet(candidate) if suffix == ".parquet" else pd.read_csv(candidate)
                )
                break
        else:
            return None
    return RawTables(
        stays=frames["stays"],
        hourly=frames["hourly"],
        cultures=frames["cultures"],
        antibiotics=frames["antibiotics"],
        provenance={"source": str(directory)},
    )


def age_band(age: pd.Series) -> pd.Series:
    """Evaluation-only age strata. Never a feature."""
    return pd.cut(
        pd.to_numeric(age, errors="coerce"),
        bins=[-np.inf, 64.99, 79.99, np.inf],
        labels=["under_65", "65_79", "80_plus"],
    ).astype("string")


def filter_cohort(stays: pd.DataFrame, cfg: LabelConfig) -> pd.DataFrame:
    """Adults only, minimum length of stay, one eligible stay per subject."""
    out = stays.copy()
    if "age" in out.columns:
        out = out[pd.to_numeric(out["age"], errors="coerce") >= 18]
    out = out[pd.to_numeric(out["los_hours"], errors="coerce") >= cfg.min_los_hours]
    if "intime" in out.columns:
        out = out.sort_values(["subject_id", "intime"])
    else:
        out = out.sort_values("stay_id")
    out = out.drop_duplicates(subset=["subject_id"], keep="first")
    return out.reset_index(drop=True)


def build_cohort(
    raw: RawTables,
    settings: Settings | None = None,
    label_cfg: LabelConfig | None = None,
    *,
    write: bool = False,
) -> CohortResult:
    """Filter stays, derive Sepsis-3 labels, and expand the patient-hour task.

    The protected attributes are attached to ``stays`` (and therefore to the evaluation
    frame) but :func:`sepsis_risk.features.build_features` removes them from X.
    """
    s = settings or Settings()
    cfg = label_cfg or LabelConfig.from_settings(s)

    stays = filter_cohort(raw.stays, cfg)
    keep = set(stays["stay_id"])
    hourly = raw.hourly[raw.hourly["stay_id"].isin(keep)].copy()
    cultures = raw.cultures[raw.cultures["stay_id"].isin(keep)] if not raw.cultures.empty else raw.cultures
    antibiotics = (
        raw.antibiotics[raw.antibiotics["stay_id"].isin(keep)] if not raw.antibiotics.empty else raw.antibiotics
    )

    labels = build_sepsis3_labels(stays, hourly, cultures, antibiotics, cfg)
    matrix = make_patient_hour_matrix(labels, cfg)
    if matrix.empty:
        raise ValueError(
            "Empty patient-hour matrix: no stay satisfied the at-risk window. Check "
            "min_los_hours and lead_buffer_hours against the dataset's length-of-stay distribution."
        )
    matrix = matrix.merge(
        stays[["stay_id", "subject_id", "age", "sex", "race_category", "admission_category"]],
        on="stay_id",
        how="left",
    )
    matrix["age_band"] = age_band(matrix["age"])
    matrix["first_icu_stay"] = True

    result = CohortResult(
        stays=stays,
        labels=labels,
        hourly=hourly,
        matrix=matrix,
        positive_rate=float(np.mean(matrix["y"].to_numpy(dtype="float64"))),
        stay_positive_rate=float(np.mean(labels["sepsis"].to_numpy(dtype=bool))) if len(labels) else 0.0,
    )
    if write:
        s.processed_dir.mkdir(parents=True, exist_ok=True)
        write_frame(matrix, s.processed_dir / "patient_hour_matrix")
        write_frame(labels, s.processed_dir / "labels")
    return result


def write_frame(frame: pd.DataFrame, stem: Path) -> Path:
    """Parquet when an engine is installed, CSV otherwise. Never silently skip the write."""
    try:
        target = stem.with_suffix(".parquet")
        frame.to_parquet(target, index=False)
        return target
    except (ImportError, OSError):
        target = stem.with_suffix(".csv")
        frame.to_csv(target, index=False)
        return target


def read_frame(directory: Path | str, stem: str) -> pd.DataFrame | None:
    """Read ``stem.parquet`` or ``stem.csv`` from ``directory``, whichever exists."""
    directory = Path(directory)
    parquet, csv = directory / f"{stem}.parquet", directory / f"{stem}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    return None


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


@dataclass
class Splits:
    """Patient-disjoint, temporally ordered split keys."""

    train_stays: list[object]
    calibration_stays: list[object]
    test_stays: list[object]
    date_bounds: dict[str, tuple[str, str]]

    @property
    def all_stays(self) -> Iterable[object]:
        return [*self.train_stays, *self.calibration_stays, *self.test_stays]


def temporal_split(
    stays: pd.DataFrame,
    train_fraction: float = 0.70,
    calibration_fraction: float = 0.10,
    *,
    date_col: str = "intime",
) -> Splits:
    """Split by ICU admission time, keeping every subject inside exactly one split.

    Subjects are ordered by their first admission; the earliest ~70 percent train, the next
    ~10 percent is used to fit calibration and to choose the threshold, and the most recent
    ~20 percent is the test set. Random splitting is rejected here because repeated rows from
    one stay leak identity and treatment context, and because a model that cannot survive a
    temporal split cannot survive deployment.
    """
    if not 0.0 < train_fraction < 1.0 or not 0.0 < calibration_fraction < 1.0:
        raise ValueError("fractions must be in (0, 1)")
    if train_fraction + calibration_fraction >= 1.0:
        raise ValueError("train + calibration must leave a non-empty test split")

    table = stays.copy()
    if date_col in table.columns:
        table = table.sort_values(date_col, kind="mergesort")
    else:
        table = table.sort_values("subject_id", kind="mergesort")

    subjects = table["subject_id"].drop_duplicates().to_numpy()
    n = len(subjects)
    n_train = max(1, int(np.floor(n * train_fraction)))
    n_cal = max(1, int(np.floor(n * calibration_fraction))) if n - n_train > 1 else 0
    train_subj = set(subjects[:n_train].tolist())
    cal_subj = set(subjects[n_train : n_train + n_cal].tolist())
    test_subj = set(subjects[n_train + n_cal :].tolist())
    if not (test_subj := test_subj - train_subj - cal_subj):
        raise ValueError("test split is empty; widen the cohort or reduce the fractions")

    def stay_ids(members: set[object]) -> list[object]:
        return table.loc[table["subject_id"].isin(members), "stay_id"].tolist()

    bounds: dict[str, tuple[str, str]] = {}
    if date_col in table.columns:
        for name, members in (("train", train_subj), ("calibration", cal_subj), ("test", test_subj)):
            sub = table[table["subject_id"].isin(members)][date_col]
            if len(sub):
                bounds[name] = (str(pd.to_datetime(sub.min()).date()), str(pd.to_datetime(sub.max()).date()))
    return Splits(
        train_stays=stay_ids(train_subj),
        calibration_stays=stay_ids(cal_subj),
        test_stays=stay_ids(test_subj),
        date_bounds=bounds,
    )
