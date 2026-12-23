"""Clinical utility: decision-curve analysis, alert burden, and lead time.

AUROC says nothing about whether a threshold is worth acting on. This module produces the
three numbers that decide it: net benefit against the treat-all and treat-none strategies,
alerts per 100 bed-days, and the lead-time distribution of detected onsets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import MIN_ACTIONABLE_LEAD_HOURS, SUCCESS_TARGETS, THRESHOLD_GRID

__all__ = [
    "net_benefit",
    "treat_all_net_benefit",
    "decision_curve",
    "confusion_at_threshold",
    "alerts_per_100_bed_days",
    "lead_time_table",
    "lead_time_stats",
    "sensitivity_with_lead_time",
    "ThresholdChoice",
    "choose_threshold",
    "utility_report",
]


def _as_bool_alert(p: np.ndarray, tau: float) -> np.ndarray:
    return np.asarray(p, dtype="float64") >= float(tau)


def net_benefit(y: np.ndarray, alert: np.ndarray | Sequence[bool], tau: float) -> float:
    """Decision-curve net benefit per patient: ``TP/n - FP/n * (tau / (1 - tau))``.

    ``tau`` is the exchange weight, not a rounding detail: it is the price of one
    false alert in units of one true detection at that operating point, so the
    number is only comparable to :func:`treat_all_net_benefit` - which takes the
    same ``tau`` - if the same weight is applied. Dropping it made the sweep
    constant in ``tau`` and biased the argmax toward 0.5, the one threshold where
    the weight happens to equal 1.
    """
    y = np.asarray(y, dtype="float64")
    a = np.asarray(alert, dtype=bool)
    if y.size == 0:
        return float("nan")
    if not 0.0 < float(tau) < 1.0:
        return float("nan")
    tp = float(np.sum((a) & (y > 0.5)))
    fp = float(np.sum((a) & (y <= 0.5)))
    return (tp - fp * (float(tau) / (1.0 - float(tau)))) / y.size


def treat_all_net_benefit(y: np.ndarray, tau: float) -> float:
    """Net benefit of the "screen everyone" strategy: ``prev - (1 - prev) * tau/(1-tau)``."""
    prev = float(np.mean(np.asarray(y, dtype="float64")))
    if not 0.0 < tau < 1.0:
        return float("nan")
    return prev - (1.0 - prev) * (tau / (1.0 - tau))


def treat_none_net_benefit() -> float:
    """The reference strategy, always exactly zero."""
    return 0.0


def decision_curve(
    y: np.ndarray,
    p: np.ndarray,
    taus: Sequence[float] = THRESHOLD_GRID,
    *,
    model_name: str = "model",
) -> pd.DataFrame:
    """Tidy sweep: one row per threshold with model, treat-all, and treat-none net benefit."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    rows = []
    for tau in taus:
        if not 0.0 < tau < 1.0:
            continue
        alert = _as_bool_alert(p, tau)
        rows.append(
            {
                "threshold": float(tau),
                "model": model_name,
                "net_benefit": net_benefit(y, alert, tau),
                "net_benefit_treat_all": treat_all_net_benefit(y, tau),
                "net_benefit_treat_none": treat_none_net_benefit(),
                "sensitivity": _safe_div(np.sum(alert & (y > 0.5)), np.sum(y > 0.5)),
                "specificity": _safe_div(np.sum((~alert) & (y <= 0.5)), np.sum(y <= 0.5)),
                "ppv": _safe_div(np.sum(alert & (y > 0.5)), np.sum(alert)),
                "alert_rate": float(np.mean(alert)) if alert.size else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _safe_div(num: float | int, den: float | int) -> float:
    den = float(den)
    return float(num) / den if den > 0 else float("nan")


def confusion_at_threshold(y: np.ndarray, p: np.ndarray, tau: float) -> dict[str, float]:
    """TP/FP/FN/TN plus precision and recall at the operating point."""
    y = np.asarray(y, dtype="float64")
    alert = _as_bool_alert(p, tau)
    tp = float(np.sum(alert & (y > 0.5)))
    fp = float(np.sum(alert & (y <= 0.5)))
    fn = float(np.sum((~alert) & (y > 0.5)))
    tn = float(np.sum((~alert) & (y <= 0.5)))
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "alert_rate": _safe_div(tp + fp, tp + fp + fn + tn),
    }


def stay_day_trigger_levels(
    frame: pd.DataFrame,
    p: np.ndarray | None = None,
    *,
    alert_col: str = "p_calibrated",
    stay_col: str = "stay_id",
    hour_col: str = "hour",
) -> pd.DataFrame:
    """Collapse the row-level scores to one *trigger level* per stay-day.

    A stay-day only raises an alert if the threshold is crossed and *held* for two consecutive
    scored hours, so the level that matters is the smaller of the last two scores in that
    stay-day. Returning levels instead of a single count means a threshold sweep costs one
    comparison instead of a group-by per candidate, and it guarantees the reported burden and the
    burden the threshold was selected under are the same number.

    Returns one row per stay-day with ``level`` (NaN where the day has a single scored row, which
    can never alert) and ``scored`` = 1 always, so the caller keeps the bed-day denominator.
    """
    if frame.empty:
        return pd.DataFrame(columns=["level", "scored"])
    df = frame.sort_values([stay_col, hour_col], kind="mergesort")
    values = (
        np.asarray(p, dtype="float64")
        if p is not None
        else pd.to_numeric(df[alert_col], errors="coerce").to_numpy("float64")
    )
    series = pd.Series(values, index=df.index)
    prev = series.groupby(df[stay_col], sort=False).shift(1)
    held = np.minimum(series.to_numpy("float64"), prev.to_numpy("float64"))
    day = np.floor(df[hour_col].to_numpy("float64") / 24.0)
    last_row_of_day = ~df.assign(_day=day).duplicated([stay_col, "_day"], keep="last")
    return pd.DataFrame({"level": held[last_row_of_day.to_numpy()], "scored": 1.0})


def alerts_per_100_bed_days(
    frame: pd.DataFrame,
    tau: float,
    *,
    alert_col: str = "p_calibrated",
    stay_col: str = "stay_id",
    hour_col: str = "hour",
    p: np.ndarray | None = None,
) -> float:
    """Alerts fired per 100 occupied bed-days, scored on the at-risk rows.

    One alert per stay per 24 hours is the clinically meaningful count: a stay that crosses
    the threshold for six consecutive hours is one alert, not six. Suppressing repeat alerts
    within a day is what makes this metric match what a nurse actually experiences.
    """
    cells = stay_day_trigger_levels(frame, p, alert_col=alert_col, stay_col=stay_col, hour_col=hour_col)
    bed_days = float(cells["scored"].sum()) if len(cells) else 0.0
    if bed_days <= 0:
        return float("nan")
    alerts = float(np.sum(cells["level"].to_numpy("float64") >= float(tau)))
    return float(100.0 * alerts / bed_days)


def lead_time_table(
    matrix: pd.DataFrame,
    p: np.ndarray,
    tau: float,
    *,
    t_sep_col: str = "t_sep_hour",
    hour_col: str = "hour",
    stay_col: str = "stay_id",
    p_col: str | None = None,
) -> pd.DataFrame:
    """Per-onset lead times: the first sustained alert before ``t_sep``.

    Only stays with an onset inside the scored window appear here; the denominator is what
    :func:`sensitivity_with_lead_time` reports against.
    """
    df = matrix.copy()
    scores = np.asarray(p, dtype="float64") if p_col is None else df[p_col].to_numpy("float64")
    df["_score"] = scores
    events = df[df[t_sep_col].notna()]
    rows = []
    for sid, g in events.groupby(stay_col, sort=False):
        t_sep = float(g[t_sep_col].iloc[0])
        before = g[g[hour_col] < t_sep]
        if before.empty:
            continue
        alerted = before[before["_score"].to_numpy("float64") >= tau]
        rows.append(
            {
                "stay_id": sid,
                "t_sep_hour": t_sep,
                "first_alert_hour": float(alerted[hour_col].min()) if len(alerted) else np.nan,
                "lead_hours": float(t_sep - alerted[hour_col].min()) if len(alerted) else np.nan,
                "detected": bool(len(alerted) > 0),
            }
        )
    return pd.DataFrame(rows)


def lead_time_stats(table: pd.DataFrame) -> dict[str, float]:
    """Distribution of lead times among detected onsets."""
    if table.empty:
        return {"n_onsets": 0.0, "n_detected": 0.0, "median_lead_hours": float("nan")}
    detected = table[table["detected"].astype(bool)]["lead_hours"].to_numpy("float64")
    return {
        "n_onsets": float(len(table)),
        "n_detected": float(len(detected)),
        "median_lead_hours": float(np.median(detected)) if detected.size else float("nan"),
        "p25_lead_hours": float(np.percentile(detected, 25)) if detected.size else float("nan"),
        "p90_lead_hours": float(np.percentile(detected, 90)) if detected.size else float("nan"),
    }


def sensitivity_with_lead_time(
    table: pd.DataFrame, min_lead_hours: float = MIN_ACTIONABLE_LEAD_HOURS
) -> float:
    """Fraction of onsets alerted at least ``min_lead_hours`` before onset.

    Recall computed on the row matrix overstates value: an alert 15 minutes before onset is
    clinically indistinguishable from no alert.
    """
    if table.empty:
        return float("nan")
    ok = table["lead_hours"].to_numpy("float64")
    return float(np.mean(np.nan_to_num(ok, nan=-1.0) >= min_lead_hours))


@dataclass
class ThresholdChoice:
    """Frozen operating point plus the evidence behind it."""

    tau: float
    net_benefit: float
    alerts_per_100_bed_days: float
    sensitivity_with_lead_time: float
    maximised_subject_to_burden: bool = True
    notes: dict[str, float] = field(default_factory=dict)


def choose_threshold(
    y: np.ndarray,
    p: np.ndarray,
    bed_days: float,
    taus: Sequence[float] = THRESHOLD_GRID,
    *,
    max_alerts_per_100_bed_days: float = SUCCESS_TARGETS["alerts_per_100_bed_days"][0],
    min_net_benefit: float = 0.0,
    frame: pd.DataFrame | None = None,
) -> ThresholdChoice:
    """Pick the highest-net-benefit threshold whose alert burden stays inside the budget.

    ``bed_days`` is the total occupied bed-days represented by the scored rows (one row equals
    one hour, so ``bed_days = n_rows / 24``). Constraints are applied before the objective, so
    an attractive-but-unusable alert rate can never win.

    When ``frame`` (the scored patient-hour frame with ``stay_id`` and ``hour``) is supplied, the
    burden constraint uses the *de-duplicated* stay-day alert count that the release report also
    uses. Without it the constraint silently counts raw hourly rows, which is roughly an order of
    magnitude stricter than what a nurse experiences, and a threshold could then pass selection
    while failing the metric it was selected on.
    """
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    if bed_days <= 0:
        raise ValueError("bed_days must be positive")

    cells = (
        stay_day_trigger_levels(frame, p)
        if frame is not None and {"stay_id", "hour"}.issubset(getattr(frame, "columns", ()))
        else None
    )
    occupied_days = float(len(cells)) if cells is not None else float(bed_days)

    def burden(tau: float) -> float:
        if cells is None:
            return 100.0 * float(np.sum(_as_bool_alert(p, tau))) / bed_days
        if occupied_days <= 0:
            return float("nan")
        return 100.0 * float(np.sum(cells["level"].to_numpy("float64") >= float(tau))) / occupied_days

    best: ThresholdChoice | None = None
    for tau in taus:
        if not 0.0 < tau < 1.0:
            continue
        alert = _as_bool_alert(p, tau)
        bur = burden(tau)
        nb = net_benefit(y, alert, tau)
        if not (bur <= max_alerts_per_100_bed_days) or nb <= min_net_benefit:
            continue
        if best is None or nb > best.net_benefit:
            best = ThresholdChoice(
                tau=float(tau),
                net_benefit=nb,
                alerts_per_100_bed_days=bur,
                sensitivity_with_lead_time=float(_safe_div(np.sum(alert & (y > 0.5)), np.sum(y > 0.5))),
                notes={"row_alert_rate": 100.0 * float(np.mean(alert))},
            )
    if best is None:
        # Fall back to the least-burden threshold and flag it: an unusable operating point is a
        # finding to report, not something to hide behind a silent default.
        tau = min((t for t in taus if 0.0 < t < 1.0), key=burden, default=float(taus[-1]))
        alert = _as_bool_alert(p, tau)
        best = ThresholdChoice(
            tau=float(tau),
            net_benefit=net_benefit(y, alert, tau),
            alerts_per_100_bed_days=burden(tau),
            sensitivity_with_lead_time=float(_safe_div(np.sum(alert & (y > 0.5)), np.sum(y > 0.5))),
            maximised_subject_to_burden=False,
            notes={"why": 1.0, "row_alert_rate": 100.0 * float(np.mean(alert))},
        )
    return best


def utility_report(
    matrix: pd.DataFrame,
    p: np.ndarray,
    *,
    tau: float,
    t_sep_col: str = "t_sep_hour",
    stay_col: str = "stay_id",
    hour_col: str = "hour",
) -> dict[str, float]:
    """Bundle the utility metrics for one model at one frozen threshold."""
    y = matrix["y"].to_numpy("float64")
    bed_days = float(len(y)) / 24.0
    alert = _as_bool_alert(p, tau)
    table = lead_time_table(matrix, p, tau, t_sep_col=t_sep_col, hour_col=hour_col, stay_col=stay_col)
    stats = lead_time_stats(table)
    return {
        "net_benefit_at_threshold": net_benefit(y, alert, tau),
        "net_benefit_treat_all": treat_all_net_benefit(y, tau),
        "net_benefit_treat_none": treat_none_net_benefit(),
        "alerts_per_100_bed_days": float(100.0 * np.sum(alert) / bed_days) if bed_days else float("nan"),
        "sensitivity_with_lead_time": sensitivity_with_lead_time(table),
        "median_lead_time_hours": stats["median_lead_hours"],
        "n_onsets_scored": stats["n_onsets"],
        "bed_days": bed_days,
        **confusion_at_threshold(y, p, tau),
    }
