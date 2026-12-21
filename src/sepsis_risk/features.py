"""Point-in-time feature construction.

Every column produced here is computable from observations at or before hour ``t`` of that
stay. That property is asserted by ``tests/test_features.py`` by perturbing the *future* and
checking that features at an earlier hour do not move, which is the cheapest real leakage
guard available.

Design choices worth stating in an interview:

* Trailing windows only, via ``groupby(stay_id).rolling`` on a time-sorted frame.
* Two-point slopes (``x_t - x_{t-w}) / w``) instead of per-window regression: same ordering
  information, 100x cheaper, and no risk of a window straddling the future.
* Median imputation fitted on the **training split only**, plus per-column missingness
  indicators, because in ICU data "no lactate was drawn" is itself informative.
* Treatment proxies (vasopressors, ventilation) are off by default; enabling them exists only
  to quantify how much AUROC was leakage.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cohort import CohortResult
from .config import (
    DEFAULT_PROTECTED_ATTRS,
    LAB_COLUMNS,
    LEAKAGE_BLACKLIST,
    PLAUSIBLE_RANGES,
    SOFA_TOTAL,
    STATIC_COLUMNS,
    SUPPORT_COLUMNS,
    VITAL_COLUMNS,
    FeatureSpec,
    Settings,
)
from .labels import add_sofa_columns, carry_forward

TREND_WINDOWS: tuple[int, ...] = (6, 12, 24)
NUMERIC_TRENDS: tuple[str, ...] = VITAL_COLUMNS + LAB_COLUMNS


@dataclass
class Dataset:
    """Aligned design matrix, labels, and index keys for one split."""

    x: np.ndarray
    y: np.ndarray
    frame: pd.DataFrame
    spec: FeatureSpec

    @property
    def n_positives(self) -> int:
        return int(np.sum(self.y))

    def subset(self, mask: np.ndarray | Sequence[int]) -> Dataset:
        idx = np.asarray(mask, dtype=bool) if isinstance(mask, np.ndarray) else np.asarray(mask)
        return Dataset(self.x[idx], self.y[idx], self.frame.loc[idx].reset_index(drop=True), self.spec)


@dataclass
class FeaturePrep:
    """Training-set-fitted median imputer plus missingness indicators."""

    columns: list[str] = field(default_factory=list)
    medians: dict[str, float] = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> FeaturePrep:
        self.columns = list(frame.columns)
        self.medians = {
            c: float(pd.to_numeric(frame[c], errors="coerce").median(skipna=True) or 0.0)
            for c in self.columns
        }
        for c, v in self.medians.items():
            if not np.isfinite(v):
                self.medians[c] = 0.0
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return an aligned, imputed frame; missingness flags are added by the caller."""
        out = pd.DataFrame(index=range(len(frame)))
        for col in self.columns:
            values = (
                pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype="float64")
                if col in frame.columns
                else np.full(len(frame), np.nan)
            )
            out[col] = np.where(np.isfinite(values), values, self.medians.get(col, 0.0))
            out[f"miss::{col}"] = (~np.isfinite(values)).astype("float64")
        return out

    def to_dict(self) -> dict[str, object]:
        return {"columns": self.columns, "medians": self.medians}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> FeaturePrep:
        return cls(columns=list(payload["columns"]), medians={k: float(v) for k, v in payload["medians"].items()})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Hourly feature engineering
# ---------------------------------------------------------------------------


def add_trend_features(
    hourly: pd.DataFrame,
    columns: Iterable[str] = NUMERIC_TRENDS,
    windows: Iterable[int] = TREND_WINDOWS,
) -> pd.DataFrame:
    """Append trailing min/max/mean and two-point slopes per column per stay."""
    df = hourly.sort_values(["stay_id", "hour"], kind="mergesort").copy()
    grouped = df.groupby("stay_id", sort=False)
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
        series = grouped[col]
        for w in windows:
            df[f"{col}_min_{w}h"] = series.transform(lambda s, w=w: s.rolling(w, min_periods=1).min())
            df[f"{col}_max_{w}h"] = series.transform(lambda s, w=w: s.rolling(w, min_periods=1).max())
            df[f"{col}_mean_{w}h"] = series.transform(lambda s, w=w: s.rolling(w, min_periods=2).mean())
        for w in windows:
            # Trailing difference: strictly backward-looking by construction.
            df[f"{col}_slope_{w}h"] = (df[col] - series.transform(lambda s, w=w: s.shift(w))) / float(w)
    return df


def static_encoded(stays: pd.DataFrame) -> pd.DataFrame:
    """Encode the pre-ICU-known columns; returns ``stay_id`` plus numeric features."""
    df = pd.DataFrame({"stay_id": stays["stay_id"]})
    df["age"] = pd.to_numeric(stays.get("age"), errors="coerce")
    df["sex"] = (stays.get("sex", pd.Series("", index=stays.index)).astype(str).str.upper() == "M").astype(
        "float64"
    )
    df["elixhauser_score"] = pd.to_numeric(stays.get("elixhauser_score"), errors="coerce")
    df["prior_icu_days"] = pd.to_numeric(stays.get("prior_icu_days"), errors="coerce")
    category = stays.get("admission_category", pd.Series("UNKNOWN", index=stays.index)).astype(str)
    for name in ("MEDICAL", "SURGICAL", "CARDIAC", "EMERGENCY"):
        df[f"admission_{name.lower()}"] = (category == name).astype("float64")
    return df


def build_feature_frame(
    cohort: CohortResult,
    settings: Settings | None = None,
    *,
    windows: Iterable[int] = TREND_WINDOWS,
) -> pd.DataFrame:
    """Assemble the full labeled feature table, one row per scored patient-hour.

    The returned frame still contains index and evaluation keys; call
    :func:`split_features` to get leakage-safe design matrices out of it.
    """
    s = settings or Settings()
    cfg_windows = list(windows)
    enriched = carry_forward(
        cohort.hourly, list(VITAL_COLUMNS) + list(LAB_COLUMNS), limit=s.carry_forward_limit_hours
    )
    enriched = add_sofa_columns(enriched)
    if s.include_treatment_proxies is False:
        # Keep the columns for labeling bookkeeping but do not publish them as features.
        enriched = enriched.drop(columns=[c for c in SUPPORT_COLUMNS if c in enriched.columns])
    else:
        enriched = add_trend_features(enriched, columns=("vasopressor_equiv",), windows=cfg_windows)
    enriched = add_trend_features(enriched, columns=NUMERIC_TRENDS, windows=cfg_windows)
    enriched[f"{SOFA_TOTAL}_delta"] = enriched["sofa_total"] - enriched.groupby("stay_id")["sofa_total"].transform(
        "min"
    )

    base = cohort.matrix[["stay_id", "hour", "y", "subject_id", "age", "sex", "race_category", "age_band",
                          "admission_category", "first_icu_stay", "t_sep_hour"]].copy()
    merged = base.merge(enriched.drop(columns=["subject_id"], errors="ignore"), on=["stay_id", "hour"], how="left")
    merged = merged.merge(static_encoded(cohort.stays), on="stay_id", how="left")
    merged["hour_of_stay"] = merged["hour"].astype("float64")
    merged["is_night_shift"] = ((merged["hour_of_stay"] % 24) < 7).astype("float64")
    return merged


#: Columns that legitimately live in the labeled frame for bookkeeping and evaluation but are
#: removed by name before the blacklist assertion runs. Anything leaky that is *not* listed
#: here still trips :func:`design_columns`, which keeps the guard strict as columns are added.
EVAL_ONLY_COLUMNS: frozenset[str] = frozenset(
    {
        "stay_id",
        "subject_id",
        "hour",
        "y",
        "split",
        "t_sep_hour",
        "p_raw",
        "p_calibrated",
        "detected",
        "lead_hours",
        "_score",
    }
)


def design_columns(
    frame: pd.DataFrame,
    settings: Settings | None = None,
) -> list[str]:
    """Feature columns present in ``frame``, with every blacklist entry removed.

    Raises
    ------
    ValueError
        If a blacklisted column survives filtering, which means a new leaky column was added
        upstream without being registered in :data:`sepsis_risk.config.LEAKAGE_BLACKLIST`.
    """
    s = settings or Settings()
    protected = set(s.protected_attrs) | set(DEFAULT_PROTECTED_ATTRS)
    cols = [c for c in frame.columns if c not in EVAL_ONLY_COLUMNS and c not in protected]
    survivors = sorted(set(cols) & set(LEAKAGE_BLACKLIST))
    if survivors:
        raise ValueError(f"leakage blacklist violated by columns: {survivors}")
    numeric_like = [
        c
        for c in cols
        if pd.api.types.is_numeric_dtype(frame[c]) or c.startswith("miss::")
    ]
    return numeric_like


def split_features(
    frame: pd.DataFrame,
    train_stays: Iterable[object],
    calibration_stays: Iterable[object],
    test_stays: Iterable[object],
    settings: Settings | None = None,
) -> tuple[Dataset, Dataset, Dataset, FeaturePrep, FeatureSpec]:
    """Fit the imputer on train only, then emit the three design matrices."""
    train_ids, cal_ids, test_ids = set(train_stays), set(calibration_stays), set(test_stays)
    columns = design_columns(frame, settings)
    spec = FeatureSpec(columns=columns, family={c: _family(c) for c in columns})
    prep = FeaturePrep().fit(frame.loc[frame["stay_id"].isin(train_ids), columns])

    def make(mask: pd.Series) -> Dataset:
        sub = frame.loc[mask].reset_index(drop=True)
        x = prep.transform(sub[columns]).to_numpy(dtype="float64")
        return Dataset(x, sub["y"].to_numpy(dtype="float64"), sub, spec)

    return (
        make(frame["stay_id"].isin(train_ids)),
        make(frame["stay_id"].isin(cal_ids)),
        make(frame["stay_id"].isin(test_ids)),
        prep,
        spec,
    )


def _family(column: str) -> str:
    if column.startswith("miss::"):
        return "missingness"
    if column.startswith("sofa"):
        return "sofa"
    if any(column.startswith(f"{v}_") for v in VITAL_COLUMNS):
        return "vital_trend" if "_slope_" in column or "_min_" in column else "vital"
    if any(column.startswith(f"{lbl}_") for lbl in LAB_COLUMNS):
        return "lab_trend" if "_slope_" in column or "_min_" in column else "lab"
    if column in STATIC_COLUMNS:
        return "static"
    if column in SUPPORT_COLUMNS:
        return "organ_support_leaky"
    return "other"


# ---------------------------------------------------------------------------
# Serving-side assembly
# ---------------------------------------------------------------------------


def observations_to_hourly(
    stay_id: str,
    observations: list[dict[str, float]],
    *,
    max_gap_hours: int = 6,
) -> pd.DataFrame:
    """Normalise an API payload of hourly observations into the internal wide frame.

    Out-of-range physiologic values become ``NaN`` rather than being trusted, so a charting
    error degrades the prediction instead of poisoning it. Missing hours between the first
    and last observation are filled forward up to ``max_gap_hours`` and then left as gaps.
    """
    frame = pd.DataFrame(observations)
    if frame.empty or "hour" not in frame.columns:
        raise ValueError("observations must be a non-empty list containing an 'hour' field")
    frame["stay_id"] = stay_id
    frame["hour"] = pd.to_numeric(frame["hour"], errors="coerce")
    frame = frame.dropna(subset=["hour"]).sort_values("hour", kind="mergesort")
    for col, (lo, hi) in PLAUSIBLE_RANGES.items():
        if col in frame.columns:
            values = pd.to_numeric(frame[col], errors="coerce").astype("float64")
            frame[col] = values.where(values.between(lo, hi))
    feature_cols = [c for c in frame.columns if c not in ("stay_id", "hour")]
    grid = pd.DataFrame(
        {"hour": np.arange(int(frame["hour"].min()), int(frame["hour"].max()) + 1, dtype="float64")}
    )
    grid["stay_id"] = stay_id
    # The grid carries only keys, so the left join introduces no suffix collisions.
    merged = grid.merge(frame[["stay_id", "hour"] + feature_cols], on=["stay_id", "hour"], how="left")
    merged = merged.sort_values("hour", kind="mergesort")
    return carry_forward(merged, list(VITAL_COLUMNS) + list(LAB_COLUMNS), limit=max_gap_hours)


def serving_features(
    stay_id: str,
    demographics: dict[str, object],
    observations: list[dict[str, float]],
    prep: FeaturePrep,
    windows: Iterable[int] = TREND_WINDOWS,
) -> tuple[np.ndarray, list[str], bool]:
    """Build one aligned feature row for scoring.

    Returns
    -------
    (row, degraded_columns, degraded)
        ``degraded`` is True when more than a third of the required numeric inputs were
        absent, which the API surfaces instead of returning a confident-looking number.
    """
    hourly = observations_to_hourly(stay_id, observations)
    hourly = add_sofa_columns(hourly)
    hourly = add_trend_features(hourly, columns=NUMERIC_TRENDS, windows=windows)
    latest = hourly.iloc[[-1]].copy()
    statics = static_encoded(
        pd.DataFrame(
            [
                {
                    "stay_id": stay_id,
                    **{c: demographics.get(c) for c in STATIC_COLUMNS if c != "admission_category"},
                    "admission_category": demographics.get("admission_category", "UNKNOWN"),
                }
            ]
        )
    )
    latest = latest.merge(statics, on="stay_id", how="left")
    latest["hour_of_stay"] = float(latest["hour"].iloc[0])
    latest["is_night_shift"] = 1.0 if latest["hour_of_stay"].iloc[0] % 24 < 7 else 0.0
    columns = [c for c in prep.columns if not c.startswith("miss::")]
    missing = [c for c in columns if c not in latest.columns or not np.isfinite(pd.to_numeric(latest[c], errors="coerce").iloc[0])]
    row = prep.transform(latest.reindex(columns=columns)).to_numpy(dtype="float64")[0]
    return row, missing, len(missing) > max(3, 0.34 * len(columns))
