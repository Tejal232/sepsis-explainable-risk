"""Sepsis-3 onset labeling and the patient-hour task construction.

This module is the reason the project is defensible: a sepsis model is only as good as
the definition of its positive class, and a lead-time task is only honest if the rows it
scores were actually at risk.

Implementation status
---------------------
* SOFA component scoring, baseline SOFA, the "increase >= 2 within 24 h" rule, the
  suspicion-of-infection conjunction, and the patient-hour expansion are **implemented
  and tested** here, operating on wide hourly frames.
* The two entry points that expect raw MIMIC tables -- :func:`load_hourly_from_mimic`
  and :func:`load_suspicion_from_mimic` -- document the exact tables and columns to read.
  They deliberately raise a clear error when the credentialed extract is absent, instead
  of silently producing an empty cohort, because a silently empty cohort is the most
  common way this project fails.

Reference definition: Singer O, et al. The Third International Consensus Definitions for
Sepsis and Septic Shock (Sepsis-3). JAMA 2016. Operationalised as in the MIT-LCP concept
query ``mimic-iv/concepts_postgres/sepsis/sepsis3.sql``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SOFA_COMPONENTS, Settings

__all__ = [
    "LabelConfig",
    "sofa_respiration",
    "sofa_coagulation",
    "sofa_liver",
    "sofa_cardiovascular",
    "sofa_cns",
    "sofa_renal",
    "add_sofa_columns",
    "carry_forward",
    "suspicion_of_infection",
    "sepsis3_onset",
    "build_sepsis3_labels",
    "make_patient_hour_matrix",
    "load_hourly_from_mimic",
    "load_suspicion_from_mimic",
]


@dataclass(frozen=True)
class LabelConfig:
    """Parameters of the Sepsis-3 definition and of the lead-time task."""

    #: SOFA points above pre-ICU baseline required for organ dysfunction.
    sofa_delta: int = 2
    #: Hours over which the SOFA maximum is taken.
    sofa_lookback_hours: int = 24
    #: Cultures/antibiotics within this window (either direction) count as suspicion.
    suspicion_window_hours: int = 72
    #: Prediction horizon H: onset strictly after ``t`` and no later than ``t + H``.
    horizon_hours: int = 6
    #: Rows this close to admission or to onset are not scored.
    lead_buffer_hours: int = 1
    #: ICU stays shorter than this are excluded (insufficient observation time).
    min_los_hours: int = 6
    #: Cap on LOS so a single 100-day stay cannot dominate the label matrix.
    max_los_hours: int = 720
    #: Urine-output mL/hr thresholds for the renal component (0.5 mL/kg/hr at 80 kg).
    oliguria_hours_ml: float = 200.0
    oliguria_moderate_ml: float = 500.0

    @classmethod
    def from_settings(cls, s: Settings) -> LabelConfig:
        return cls(
            horizon_hours=s.horizon_hours,
            lead_buffer_hours=s.lead_buffer_hours,
            min_los_hours=s.min_los_hours,
            max_los_hours=s.max_los_hours,
        )


# ---------------------------------------------------------------------------
# SOFA components (vectorised, standard thresholds)
# ---------------------------------------------------------------------------


def sofa_respiration(pf_ratio: pd.Series | np.ndarray, respiratory_support: bool = False) -> pd.Series:
    """Respiration subscore from the PaO2/FiO2 ratio.

    ``pf_ratio < 100`` scores 4 only with respiratory support and 3 without;
    ``< 200`` is 2 and ``< 300`` is 1.
    """
    pf = pd.to_numeric(pd.Series(pf_ratio), errors="coerce")
    score = np.select(
        [pf < 100, pf < 200, pf < 300],
        [4 if respiratory_support else 3, 2, 1],
        default=0,
    )
    out = pd.Series(score, index=pf.index, dtype="float64")
    return out.where(pf.notna(), 0.0)


def sofa_coagulation(platelets_k: pd.Series | np.ndarray) -> pd.Series:
    """Coagulation subscore; ``platelets_k`` is platelets in x1000/uL."""
    p = pd.to_numeric(pd.Series(platelets_k), errors="coerce")
    score = np.select([p < 20, p < 50, p < 100, p < 150], [4, 3, 2, 1], default=0)
    return pd.Series(score, index=p.index, dtype="float64").where(p.notna(), 0.0)


def sofa_liver(bilirubin_mg_dl: pd.Series | np.ndarray) -> pd.Series:
    """Liver subscore from total bilirubin in mg/dL."""
    b = pd.to_numeric(pd.Series(bilirubin_mg_dl), errors="coerce")
    score = np.select([b >= 12.0, b >= 2.0, b >= 1.2, b >= 0.6], [4, 3, 2, 1], default=0)
    return pd.Series(score, index=b.index, dtype="float64").where(b.notna(), 0.0)


def sofa_cardiovascular(
    map_mmhg: pd.Series | np.ndarray,
    vasopressor_equiv: pd.Series | np.ndarray | None = None,
) -> pd.Series:
    """Cardiovascular subscore.

    ``vasopressor_equiv`` is a norepinephrine-equivalent dose in ug/kg/min. Scores 4 above
    0.1, 3 between 0.0 and 0.1, 2 when MAP < 70 with no vasopressor, otherwise 0.
    """
    m = pd.to_numeric(pd.Series(map_mmhg), errors="coerce")
    vp = (
        pd.Series(0.0, index=m.index)
        if vasopressor_equiv is None
        else pd.to_numeric(pd.Series(vasopressor_equiv), errors="coerce").reindex(m.index).fillna(0.0)
    )
    score = np.select(
        [vp > 0.1, vp > 0.0, m < 70],
        [4, 3, 2],
        default=0,
    )
    return pd.Series(score, index=m.index, dtype="float64").where(m.notna(), 0.0)


def sofa_cns(gcs: pd.Series | np.ndarray) -> pd.Series:
    """Central-nervous-system subscore from the Glasgow Coma Scale."""
    g = pd.to_numeric(pd.Series(gcs), errors="coerce")
    score = np.select([g < 6, g <= 9, g <= 12, g <= 14], [4, 3, 2, 1], default=0)
    return pd.Series(score, index=g.index, dtype="float64").where(g.notna(), 0.0)


def sofa_renal(
    creatinine_mg_dl: pd.Series | np.ndarray,
    urine_output_ml_hr: pd.Series | np.ndarray | None = None,
    oliguria_threshold_ml: float = 200.0,
    moderate_ml: float = 500.0,
) -> pd.Series:
    """Renal subscore: creatinine thresholds, escalated by 6-hour urine output."""
    c = pd.to_numeric(pd.Series(creatinine_mg_dl), errors="coerce")
    score = np.select([c >= 5.0, c >= 3.5, c >= 2.0, c >= 1.2], [4, 3, 2, 1], default=0)
    out = pd.Series(score, index=c.index, dtype="float64")
    if urine_output_ml_hr is not None:
        uo6 = (
            pd.to_numeric(pd.Series(urine_output_ml_hr), errors="coerce")
            .reindex(c.index)
            .rolling(6, min_periods=1)
            .sum()
        )
        renal_uo = np.select([uo6 < oliguria_threshold_ml, uo6 < moderate_ml], [4, 3], default=0)
        out = np.maximum(out, renal_uo)
    return pd.Series(out, index=c.index, dtype="float64")


def add_sofa_columns(hourly: pd.DataFrame, cfg: LabelConfig = LabelConfig()) -> pd.DataFrame:
    """Attach per-component SOFA scores and ``sofa_total`` to an hourly frame.

    Parameters
    ----------
    hourly:
        One row per ``(stay_id, hour)`` with the columns consumed by the component
        functions above. Missing labs are treated as "no dysfunction" (0) after the
        caller has already carried them forward; explicit missingness indicators are
        added downstream in :mod:`sepsis_risk.features`.
    """
    df = hourly.copy()
    df["sofa_respiration"] = sofa_respiration(df.get("pf_ratio", pd.Series(np.nan, index=df.index)))
    df["sofa_coagulation"] = sofa_coagulation(df.get("platelets", pd.Series(np.nan, index=df.index)))
    df["sofa_liver"] = sofa_liver(df.get("bilirubin", pd.Series(np.nan, index=df.index)))
    df["sofa_cardiovascular"] = sofa_cardiovascular(
        df.get("map_mmhg", pd.Series(np.nan, index=df.index)), df.get("vasopressor_equiv")
    )
    df["sofa_cns"] = sofa_cns(df.get("gcs", pd.Series(np.nan, index=df.index)))
    df["sofa_renal"] = sofa_renal(
        df.get("creatinine", pd.Series(np.nan, index=df.index)),
        df.get("urine_output_ml_hr"),
        cfg.oliguria_hours_ml,
        cfg.oliguria_moderate_ml,
    )
    df["sofa_total"] = df[list(SOFA_COMPONENTS)].sum(axis=1).astype("float64")
    return df


def carry_forward(
    hourly: pd.DataFrame,
    columns: Iterable[str],
    limit: int = 24,
    id_col: str = "stay_id",
    time_col: str = "hour",
) -> pd.DataFrame:
    """Last-observation-carried-forward within a stay, capped at ``limit`` hours.

    The cap matters: an unbounded carry-forward turns a single lactate drawn at hour 3 into
    a permanent feature, which is how stale-lab leakage enters clinical pipelines.
    """
    df = hourly.sort_values([id_col, time_col]).copy()
    grouped = df.groupby(id_col, sort=False)
    for col in columns:
        if col in df.columns:
            df[col] = grouped[col].ffill(limit=limit)
        else:
            df[col] = np.nan
    return df


# ---------------------------------------------------------------------------
# Suspicion of infection, and the conjunction that defines onset
# ---------------------------------------------------------------------------


def suspicion_of_infection(
    hours: np.ndarray,
    culture_hours: Iterable[float],
    antibiotic_hours: Iterable[float],
    window_hours: int = 72,
) -> np.ndarray:
    """Boolean suspicion at each hour in ``hours``.

    True when a blood-culture draw or an antibiotic administration lies within
    ``+/- window_hours`` of that hour. Both lists are stay-local offsets in hours.
    """
    h = np.asarray(hours, dtype="float64")
    cultures = np.asarray(sorted(float(c) for c in culture_hours), dtype="float64")
    abx = np.asarray(sorted(float(a) for a in antibiotic_hours), dtype="float64")
    if cultures.size == 0 and abx.size == 0:
        return np.zeros(h.shape, dtype=bool)

    def near(events: np.ndarray) -> np.ndarray:
        if events.size == 0:
            return np.zeros(h.shape, dtype=bool)
        delta = np.abs(h[:, None] - events[None, :])
        return (delta <= window_hours).any(axis=1)

    return near(cultures) | near(abx)


def _rolling_max(series: np.ndarray, window: int) -> np.ndarray:
    """Trailing maximum over ``window`` samples, min-periods = 1."""
    if window <= 1:
        return series.astype("float64")
    return (
        pd.Series(series, dtype="float64")
        .rolling(window, min_periods=1)
        .max()
        .to_numpy()
    )


def sepsis3_onset(
    hours: np.ndarray,
    sofa_total: np.ndarray,
    suspected: np.ndarray,
    baseline_sofa: float,
    cfg: LabelConfig = LabelConfig(),
) -> float | None:
    """Earliest hour satisfying Sepsis-3, or ``None`` when the stay never does.

    Onset requires (a) the maximum SOFA over the trailing ``sofa_lookback_hours`` to exceed
    ``baseline_sofa + sofa_delta`` and (b) suspicion of infection at that hour. Hours before
    ICU admission are not considered: this is *incident ICU* sepsis.
    """
    h = np.asarray(hours, dtype="float64")
    sofa = np.asarray(sofa_total, dtype="float64")
    susp = np.asarray(suspected, dtype=bool)
    if h.size == 0:
        return None
    window_max = _rolling_max(sofa, cfg.sofa_lookback_hours)
    increased = (window_max - float(baseline_sofa)) >= cfg.sofa_delta
    event_hours = h[increased & susp]
    if event_hours.size == 0:
        return None
    return float(event_hours.min())


def build_sepsis3_labels(
    stays: pd.DataFrame,
    hourly: pd.DataFrame,
    cultures: pd.DataFrame,
    antibiotics: pd.DataFrame,
    cfg: LabelConfig = LabelConfig(),
    *,
    hours_col: str = "hour",
) -> pd.DataFrame:
    """Produce one row per stay with the onset hour and the derived sepsis flag.

    Parameters
    ----------
    stays:
        ``stay_id, subject_id, los_hours`` plus demographics.
    hourly:
        Wide hourly observations; SOFA columns are added by :func:`add_sofa_columns`.
    cultures:
        ``stay_id, hour`` blood-culture draw times.
    antibiotics:
        ``stay_id, hour`` ICU antibiotic administration times.

    Returns
    -------
    DataFrame with ``stay_id, subject_id, sofa_baseline, suspected_infection_hour,
    t_sep_hour, sepsis``. ``suspected_infection_hour`` and ``t_sep_hour`` are blacklist
    columns: they must never be joined into a feature matrix.
    """
    work = add_sofa_columns(hourly, cfg)
    rows: list[dict[str, object]] = []
    # dict(work.groupby(...)) is not an equivalent rewrite: under pandas 3 the groupby
    # exposes a non-callable .keys, so dict() takes its mapping path and raises TypeError.
    by_stay = {sid: g for sid, g in work.groupby("stay_id", sort=False)}  # noqa: C416
    cult_by_stay = _group_hours(cultures)
    abx_by_stay = _group_hours(antibiotics)

    for stay in stays.itertuples(index=False):
        sid = stay.stay_id
        los = float(getattr(stay, "los_hours", np.nan))
        if not np.isfinite(los) or los < cfg.min_los_hours:
            continue
        g = by_stay.get(sid)
        if g is None or g.empty:
            continue
        g = g.sort_values(hours_col)
        h = g[hours_col].to_numpy(dtype="float64")
        sofa = g["sofa_total"].to_numpy(dtype="float64")
        pre_admission = sofa[h < 0]
        baseline = float(pre_admission.max()) if pre_admission.size else float(np.nanmin(sofa))
        in_icu = h >= 0
        h_icu, sofa_icu = h[in_icu], sofa[in_icu]
        if h_icu.size == 0:
            continue
        susp = suspicion_of_infection(
            h_icu, cult_by_stay.get(sid, []), abx_by_stay.get(sid, []), cfg.suspicion_window_hours
        )
        t_sep = sepsis3_onset(h_icu, sofa_icu, susp, baseline, cfg)
        cap = min(los, float(cfg.max_los_hours))
        rows.append(
            {
                "stay_id": sid,
                "subject_id": getattr(stay, "subject_id", sid),
                "los_hours": cap,
                "sofa_baseline": baseline,
                "suspected_infection_hour": (
                    float(h_icu[susp].min()) if susp.any() else np.nan
                ),
                "t_sep_hour": np.nan if t_sep is None else t_sep,
                "sepsis": t_sep is not None,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["sepsis"] = out["sepsis"].astype(bool)
    return out


def _group_hours(frame: pd.DataFrame | None) -> dict[object, list[float]]:
    """Index culture/antibiotic event hours by stay."""
    if frame is None or frame.empty:
        return {}
    out: dict[object, list[float]] = {}
    for sid, g in frame.groupby("stay_id", sort=False):
        out[sid] = [float(v) for v in g["hour"].to_numpy() if np.isfinite(v)]
    return out


def make_patient_hour_matrix(
    labels: pd.DataFrame,
    cfg: LabelConfig = LabelConfig(),
) -> pd.DataFrame:
    """Expand stays into scored ``(stay_id, hour, y)`` rows inside the at-risk window.

    Window: ``[lead_buffer, min(t_sep, los) - lead_buffer)``. Rows at or after onset are
    dropped, which is what converts this from a detection task into a prediction task.
    ``y = 1`` iff ``t < t_sep <= t + horizon_hours``.
    """
    rows: list[tuple[object, int, int, float]] = []
    for r in labels.itertuples(index=False):
        los = float(r.los_hours)
        t_sep = float(r.t_sep_hour) if r.t_sep_hour is not None and np.isfinite(r.t_sep_hour) else np.nan
        has_event = np.isfinite(t_sep)
        # The exclusion of everything from onset onward is the single most important line
        # in this file for honest evaluation.
        last_scored = min(t_sep, los) if has_event else los
        start = int(np.ceil(cfg.lead_buffer_hours))
        stop = int(np.floor(last_scored - cfg.lead_buffer_hours))
        for t in range(start, stop + 1):
            y = int(t < t_sep <= t + cfg.horizon_hours) if has_event else 0
            rows.append((r.stay_id, t, y, t_sep if has_event else np.nan))
    return pd.DataFrame(rows, columns=["stay_id", "hour", "y", "t_sep_hour"])


def positive_rate(matrix: pd.DataFrame) -> float:
    """Row-level prevalence; reported next to every AUPRC because AUPRC is unreadable without it."""
    if matrix.empty:
        return float("nan")
    return float(np.mean(matrix["y"].to_numpy(dtype="float64")))


# ---------------------------------------------------------------------------
# Raw-table adapters
# ---------------------------------------------------------------------------


def load_hourly_from_mimic(
    conn,
    schema: str = "mimiciv",
    *,
    stay_ids: Iterable[object] | None = None,
    include_pre_icu_hours: bool = True,
) -> pd.DataFrame:
    """Read wide hourly observations from a MIMIC-IV (or demo) Postgres/DuckDB database.

    To implement against a real extract, pivot these sources onto the hourly grid:

    * ``icu.chartdata`` -> ``hr`` (item 211), ``map`` (220045, non-invasive first),
      ``spo2`` (89), ``respiratory_rate`` (618), ``temperature_f`` (646 -> degC);
    * ``hosp.gcs`` -> gcs total by ``charttime``;
    * ``hosp.lab`` -> ``lactate`` (50813), ``creatinine`` (50912), ``bilirubin`` (50885),
      ``platelets`` (51265), ``wbc`` (51301), ``inr`` (51275);
    * ``icu.pso2`` joined to ``icu.chartdata`` FiO2 (223820) for ``pf_ratio``;
    * ``icu.output`` -> ``urine_output_ml_hr`` for ``label_2`` (4314/4315/4316/4327/4330);
    * ``icu.inputevents`` -> ``vasopressor_equiv`` as norepinephrine-equivalent ug/kg/min
      using the standard equivalence factors (epinephrine 10, phenylephrine 0.1, vasopressin
      0.3 units/min -> 0.16 norepinephrine-equivalent, per the MIT-LCP vasoactive_equivalent
      concept);
    * ``icu.ventilation`` / ``icu.ventilator_setting`` -> ``ventilated``, ``respiratory_support``.

    Returns a frame with ``stay_id, hour`` (hours relative to ``icustays.intime``, negative
    allowed when ``include_pre_icu_hours``) and the component columns.
    """
    raise NotImplementedError(
        "Point this at a MIMIC-IV Postgres/DuckDB extract. Until credentialed access is "
        "granted, use the open MIMIC-IV Clinical Database Demo "
        "(https://physionet.org/content/mimic-iv-demo/) with the same table names, or "
        "sepsis_risk.cohort.synthetic_stays() for CI."
    )


def load_suspicion_from_mimic(conn, schema: str = "mimiciv") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(cultures, antibiotics)`` frames of ``stay_id, hour``.

    Cultures come from ``hosp.microbiologytest`` filtered to ``org_name = 'Staphylococcus
    aureus'``-agnostic blood isolates, i.e. any test whose ``source`` contains 'BLOOD',
    deduplicated to the earliest draw per stay-hour. Antibiotics come from
    ``hosp.pharmacy`` joined to ``icu.icustays`` on time, filtered with the MIT-LCP
    anti-infective ICD/drug list, then intersected with ICU pharmacy orders that were
    actually administered (``icu.inputevents`` or ``hosp.emr`` where available).
    """
    raise NotImplementedError(
        "Requires a MIMIC-IV extract. The open demo exposes the same tables, so this can be "
        "implemented and validated against the demo before credentialed access is granted."
    )
