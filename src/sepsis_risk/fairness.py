"""Subgroup fairness analysis and the release gate that reads it.

The stance encoded here: demographic attributes are excluded from the model and used only as
evaluation keys, because "fairness through unawareness" is not fairness, it is an unaudited
model. A subgroup that fails calibration blocks release even when the pooled numbers pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .calibration import calibration_report, expected_calibration_error
from .config import DEFAULT_PROTECTED_ATTRS, SUCCESS_TARGETS

__all__ = [
    "subgroup_table",
    "majority_reference",
    "gap_summary",
    "equalized_odds_gap",
    "demographic_parity_gap",
    "bootstrap_ci",
    "EquityReport",
    "equity_report",
    "render_markdown",
]

_MIN_BOOTSTRAP_POSITIVES = 40


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _ap(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if np.unique(y).size < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def _rates(y: np.ndarray, alert: np.ndarray) -> tuple[float, float]:
    """True-positive rate and false-positive rate at a threshold."""
    pos, neg = y > 0.5, y <= 0.5
    tpr = float(np.mean(alert[pos])) if pos.any() else float("nan")
    fpr = float(np.mean(alert[neg])) if neg.any() else float("nan")
    return tpr, fpr


def subgroup_table(
    frame: pd.DataFrame,
    attributes: Iterable[str] = DEFAULT_PROTECTED_ATTRS,
    *,
    y_col: str = "y",
    p_col: str = "p_calibrated",
    tau: float | None = None,
    min_positives: int = 30,
) -> pd.DataFrame:
    """Per-subgroup discrimination, calibration, and threshold behaviour.

    ``flag`` marks small cells that are reported with confidence intervals but excluded from
    the release gate, rather than dropped from the table: an invisible cell is how a fairness
    regression ships.
    """
    rows: list[dict[str, object]] = []
    y_all = frame[y_col].to_numpy("float64")
    p_all = frame[p_col].to_numpy("float64")
    base = {"attribute": "__overall__", "group": "all", "n": int(len(frame)),
           "positives": int(np.sum(y_all))}
    base.update(calibration_report(y_all, p_all))
    base["auroc"] = _auc(y_all, p_all)
    base["auprc"] = _ap(y_all, p_all)
    if tau is not None:
        tpr, fpr = _rates(y_all, p_all >= tau)
        base["tpr"], base["fpr"] = tpr, fpr
    rows.append(base)

    for attr in attributes:
        if attr not in frame.columns:
            continue
        for value, g in frame.groupby(attr, dropna=False, sort=True):
            y = g[y_col].to_numpy("float64")
            p = g[p_col].to_numpy("float64")
            if y.size == 0:
                continue
            rec: dict[str, object] = {"attribute": attr, "group": str(value), "n": int(len(g)),
                                      "positives": int(np.sum(y))}
            rec.update(calibration_report(y, p))
            rec["auroc"] = _auc(y, p)
            rec["auprc"] = _ap(y, p)
            if tau is not None:
                tpr, fpr = _rates(y, p >= tau)
                rec["tpr"], rec["fpr"] = tpr, fpr
            rec["flag"] = "small_cell" if int(np.sum(y)) < min_positives else ""
            rows.append(rec)
    return pd.DataFrame(rows)


def majority_reference(table: pd.DataFrame, attribute: str) -> str:
    """The adequately sized group with the most rows, used as the gap baseline."""
    sub = table[(table["attribute"] == attribute) & (table.get("flag", "") != "small_cell")]
    if sub.empty:
        sub = table[table["attribute"] == attribute]
    if sub.empty:
        return ""
    return str(sub.loc[sub["n"].idxmax(), "group"])


def gap_summary(
    table: pd.DataFrame,
    *,
    attributes: Sequence[str] = DEFAULT_PROTECTED_ATTRS,
    gate_small_cells: bool = True,
) -> dict[str, float]:
    """Maximum absolute gap of each risk metric versus each attribute's majority group."""
    metrics = ("auroc", "mean_predicted", "brier", "calibration_slope")
    worst = {m: 0.0 for m in metrics}
    detail: list[dict[str, object]] = []
    for attr in attributes:
        ref = majority_reference(table, attr)
        if not ref:
            continue
        reference = table[(table["attribute"] == attr) & (table["group"] == ref)]
        if reference.empty:
            continue
        ref_row = reference.iloc[0]
        for _, row in table[table["attribute"] == attr].iterrows():
            if row["group"] == ref:
                continue
            if gate_small_cells and row.get("flag") == "small_cell":
                continue
            for m in metrics:
                a, b = row.get(m), ref_row.get(m)
                if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
                    continue
                gap = abs(float(a) - float(b))
                if gap > worst[m]:
                    worst[m] = gap
                    detail.append({"attribute": attr, "group": row["group"], "metric": m, "gap": gap})
    return {
        "max_subgroup_auroc_gap": worst["auroc"],
        "max_subgroup_mean_risk_gap": worst["mean_predicted"],
        "max_subgroup_brier_gap": worst["brier"],
        "max_subgroup_slope_gap": worst["calibration_slope"],
    }


def equalized_odds_gap(y: np.ndarray, p: np.ndarray, group: np.ndarray, tau: float) -> float:
    """Largest TPR or FPR difference between any two groups at the operating threshold."""
    y = np.asarray(y, "float64")
    p = np.asarray(p, "float64")
    group = np.asarray(group, dtype=object)
    rates = {}
    for value in pd.unique(group):
        mask = group == value
        rates[str(value)] = _rates(y[mask], p[mask] >= tau)
    if len(rates) < 2:
        return float("nan")
    tprs = [v[0] for v in rates.values() if np.isfinite(v[0])]
    fprs = [v[1] for v in rates.values() if np.isfinite(v[1])]
    gap_tpr = max(tprs) - min(tprs) if tprs else float("nan")
    gap_fpr = max(fprs) - min(fprs) if fprs else float("nan")
    return float(np.nanmax([gap_tpr, gap_fpr]))


def demographic_parity_gap(p: np.ndarray, group: np.ndarray, tau: float) -> float:
    """Difference in alert rate between groups, independent of outcome. Flags over-alerting."""
    p = np.asarray(p, "float64")
    group = np.asarray(group, dtype=object)
    rates = [float(np.mean(p[group == v] >= tau)) for v in pd.unique(group) if np.sum(group == v)]
    return float(max(rates) - min(rates)) if len(rates) > 1 else float("nan")


def bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray], float],
    y: np.ndarray,
    p: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval; required for the small subgroups the gate excludes."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, "float64")
    p = np.asarray(p, "float64")
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if np.unique(y[idx]).size < 2:
            continue
        try:
            value = fn(y[idx], p[idx])
        except Exception:  # pragma: no cover - metric undefined on a resample
            continue
        if np.isfinite(value):
            values.append(float(value))
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 100 * alpha / 2)), float(np.percentile(values, 100 * (1 - alpha / 2)))


@dataclass
class EquityReport:
    """Machine-readable fairness verdict; the source of ``docs/fairness-report.md``."""

    table: pd.DataFrame
    gaps: dict[str, float]
    failures: list[dict[str, object]] = field(default_factory=list)
    passed: bool = False
    targets: dict[str, tuple[float, str]] = field(
        default_factory=lambda: {
            k: v for k, v in SUCCESS_TARGETS.items() if k.startswith("max_subgroup")
        }
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "gaps": self.gaps,
            "passed": self.passed,
            "failures": self.failures,
            "subgroups": self.table.to_dict("records"),
        }


def equity_report(
    frame: pd.DataFrame,
    attributes: Sequence[str] = DEFAULT_PROTECTED_ATTRS,
    *,
    tau: float = 0.10,
    y_col: str = "y",
    p_col: str = "p_calibrated",
    targets: dict[str, tuple[float, str]] | None = None,
) -> EquityReport:
    """Build the subgroup table, compute gaps, and apply the release gate.

    A subgroup whose own calibration slope lands outside 0.85-1.15 is a failure even when the
    pooled slope is perfect; that check is the substance of the fairness gate.
    """
    table = subgroup_table(frame, attributes, y_col=y_col, p_col=p_col, tau=tau)
    gaps = gap_summary(table, attributes=attributes)
    targets = targets or {
        "max_subgroup_auroc_gap": SUCCESS_TARGETS["max_subgroup_auroc_gap"],
        "max_subgroup_mean_risk_gap": SUCCESS_TARGETS["max_subgroup_mean_risk_gap"],
    }
    failures: list[dict[str, object]] = []
    for name, (limit, op) in targets.items():
        value = gaps.get(name, float("nan"))
        if not np.isfinite(value):
            continue
        breached = value > limit if op == "le" else value < limit
        if breached:
            failures.append({"check": name, "value": value, "target": limit, "operator": op})

    sub = table[table["attribute"] != "__overall__"]
    for _, row in sub[sub.get("flag", "") != "small_cell"].iterrows():
        slope = row.get("calibration_slope", float("nan"))
        if np.isfinite(slope) and not (0.85 <= float(slope) <= 1.15):
            failures.append(
                {
                    "check": "subgroup_calibration_slope",
                    "attribute": row["attribute"],
                    "group": row["group"],
                    "value": float(slope),
                    "target": "0.85-1.15",
                }
            )
    passed = not failures
    return EquityReport(table=table, gaps=gaps, failures=failures, passed=passed)


def render_markdown(report: EquityReport, *, dataset_label: str = "MIMIC-IV") -> str:
    """Human-readable report. Failing subgroups are named, never aggregated away."""
    lines = [
        "# Fairness report",
        "",
        f"Cohort: {dataset_label}. Decision-support audit only; no clinical deployment implied.",
        "",
        "## Headline gaps",
        "",
        "| Check | Value | Target | Status |",
        "|---|---|---|---|",
    ]
    for name, (limit, op) in report.targets.items():
        value = report.gaps.get(name, float("nan"))
        status = "pass" if np.isfinite(value) and value <= limit else "FAIL"
        lines.append(f"| {name} | {value:.4f} | {op} {limit} | {status} |")
    lines += [
        "",
        "## Subgroup detail",
        "",
        frame_to_markdown(report.table.round(4)),
        "",
        "## Failures",
        "",
    ]
    if not report.failures:
        lines.append("None at the configured targets. Re-check after any retraining.")
    else:
        for f in report.failures:
            lines.append(f"- {f}")
    lines += [
        "",
        "## Reading guide",
        "",
        "- `mean_predicted` is the average risk assigned to the group; a gap there means the risk",
        "  scale itself differs, which is a calibration problem at the bedside, not a ranking problem.",
        "- `flag = small_cell` groups are excluded from the gate and must be reported with",
        f"  bootstrap intervals (see :func:`bootstrap_ci`), never omitted from this table.",
        "- `expected_calibration_error` and `calibration_slope` are computed within each group.",
        "",
    ]
    return "\n".join(lines)


def frame_to_markdown(frame: pd.DataFrame, *, max_rows: int = 60) -> str:
    """Render a DataFrame as a Markdown table without the optional ``tabulate`` dependency.

    The slim serving image deliberately does not install tabulate, and a fairness report that
    crashes on a missing optional package is a report that never gets published.
    """
    if frame.empty:
        return "_(no rows)_"
    display = frame.head(max_rows)
    header = "| " + " | ".join(str(c) for c in display.columns) + " |"
    rule = "|" + "|".join(["---"] * len(display.columns)) + "|"
    body = []
    for _, row in display.iterrows():
        cells = []
        for value in row.tolist():
            if isinstance(value, float):
                cells.append("" if not np.isfinite(value) else f"{value:.4f}")
            else:
                cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    suffix = f"\n\n_{len(frame) - max_rows} further rows omitted from this render._" if len(frame) > max_rows else ""
    return "\n".join([header, rule, *body]) + suffix


def check_race_not_a_feature(columns: Iterable[str]) -> list[str]:
    """Return any protected attribute found in a feature list. Used by tests and by the trainer."""
    banned = set(DEFAULT_PROTECTED_ATTRS) | {"race", "race_category", "insurance", "distance_from_center"}
    return sorted({c for c in columns if c in banned})
