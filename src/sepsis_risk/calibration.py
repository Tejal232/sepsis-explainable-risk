"""Probability calibration: the actual deliverable of this project.

A risk score is only usable at a threshold, and "usable at a threshold" is a statement about
calibration, not discrimination. This module implements the three recalibration families the
README compares, the metrics that decide between them, and the per-group diagnostics that stop
a pooled calibration result from hiding a subgroup that is badly scaled.

Everything here works on plain arrays and has no optional dependencies beyond scikit-learn and
scipy, so it runs identically in Lambda, in the notebook, and in CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

__all__ = [
    "logit",
    "sigmoid",
    "brier_score",
    "expected_calibration_error",
    "calibration_slope_intercept",
    "calibration_slope_detail",
    "reliability_curve",
    "TemperatureScaler",
    "PlattScaler",
    "IsotonicScaler",
    "CalibrationBundle",
    "select_calibrator",
    "calibration_report",
    "group_calibration_report",
]

#: Probability floor used before taking a logit. It has to be far below anything a saturating
#: score model can produce: at ``1e-4`` a logistic with log-odds of -30 puts 84% of rows on the
#: *same* value, the recalibration problem becomes separable, and the calibration slope is
#: undefined rather than merely large. ``1e-12`` keeps ~96% of rows distinct in practice.
_EPS = 1e-12


def logit(p: np.ndarray | Sequence[float], eps: float = _EPS) -> np.ndarray:
    """Numerically stable log-odds of a probability vector."""
    q = np.clip(np.asarray(p, dtype="float64"), eps, 1.0 - eps)
    return np.log(q / (1.0 - q))


def sigmoid(z: np.ndarray | Sequence[float]) -> np.ndarray:
    """Logistic function with overflow protection."""
    x = np.asarray(z, dtype="float64")
    out = np.empty_like(x)
    pos, neg = x >= 0, x < 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[neg])
    out[neg] = e / (1.0 + e)
    return out


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of the probability forecast; the primary calibration metric here."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    if y.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Equal-count binned ECE: weighted mean gap between mean predicted and observed risk."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    if y.size == 0 or n_bins < 1:
        return float("nan")
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if edges.size < 2:
        return float(abs(p.mean() - y.mean()))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
    total = 0.0
    for b in range(edges.size - 1):
        mask = idx == b
        if not mask.any():
            continue
        total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def _fit_logistic_1d(z: np.ndarray, y: np.ndarray, *, ridge: float = 1e-6, iters: int = 60) -> tuple[float, float]:
    """Two-parameter logistic fit of ``y`` on ``z`` by damped Newton-Raphson.

    Written directly rather than through ``sklearn.linear_model.LogisticRegression`` because
    the scikit-learn regularisation API changed across the 1.x line (``penalty`` removed,
    ``C`` deprecated in favour of ``alpha``), and a calibration slope must be computed
    identically in the notebook, in Lambda, and in CI regardless of the installed version.

    The damping matters more than it looks. A saturating score model (thousands of rows pinned at
    the probability clip) makes this one-dimensional problem *separable*, and the unpenalised MLE
    then runs off to infinity: the Newton step stops shrinking and the reported slope becomes a
    meaningless 1e7. Each step is therefore halved until the penalised objective improves, and
    callers use :func:`_fit_bounded_logistic_1d` to get an estimate that always exists.
    """
    z = np.asarray(z, dtype="float64")
    y = np.asarray(y, dtype="float64")
    X = np.column_stack([np.ones_like(z), z])
    beta = np.array([np.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6)), 1.0])

    def objective(b: np.ndarray) -> float:
        eta = X @ b
        # log-sigmoid without overflow: log(sigmoid(t)) = -log1p(exp(-t)).
        ll = float(np.sum(y * (-np.logaddexp(0.0, -eta)) + (1 - y) * (-np.logaddexp(0.0, eta))))
        return -ll + 0.5 * ridge * float(b @ b)

    f = objective(beta)
    for _ in range(iters):
        eta = X @ beta
        p = sigmoid(eta)
        w = np.clip(p * (1 - p), 1e-10, None)
        grad = X.T @ (y - p) - ridge * beta
        hess = -(X.T * w) @ X - ridge * np.eye(2)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:  # pragma: no cover - singular information matrix
            break
        # Backtracking: accept the full Newton step only if it decreases the objective.
        for shrink in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = beta - shrink * step
            f_candidate = objective(candidate)
            if np.isfinite(f_candidate) and f_candidate <= f + 1e-12:
                beta, f = candidate, f_candidate
                break
        else:
            break  # no descent direction found: the iterate is as converged as it will get
        if not np.isfinite(beta).all():
            break
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[1]), float(beta[0])


#: Ridge values tried by :func:`_fit_bounded_logistic_1d`, smallest (least shrinkage) first.
RIDGE_LADDER: tuple[float, ...] = (1e-6, 1e-3, 1e-1, 1.0, 5.0, 20.0)


def _fit_bounded_logistic_1d(
    z: np.ndarray, y: np.ndarray, *, max_coef: float = 25.0
) -> tuple[float, float, float]:
    """Calibration slope/intercept that always exists, plus the ridge that made it exist.

    Returns ``(slope, intercept, ridge)`` with ``nan`` when even a heavily penalised fit cannot be
    brought inside ``|coef| <= max_coef``. The ladder is the honest way to handle a degenerate
    recalibration problem: rather than printing an unbounded MLE or silently dropping the metric,
    the shrinkage that produced the number travels with it, so a slope of 0.5 fitted at
    ``ridge=20`` is visibly a different animal from a slope of 0.5 fitted at ``ridge=1e-6``.
    """
    for ridge in RIDGE_LADDER:
        slope, intercept = _fit_logistic_1d(z, y, ridge=ridge)
        if np.isfinite(slope) and np.isfinite(intercept) and abs(slope) <= max_coef and abs(intercept) <= max_coef:
            return slope, intercept, ridge
    return float("nan"), float("nan"), RIDGE_LADDER[-1]


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Slope and intercept from logistic regression of the outcome on ``logit(p)``.

    Slope below 1 means over-confident risks (the classic "looks sharp, is not" model); above
    1 means under-confident. Both are release-blocking outside 0.8-1.2, per
    ``docs/evaluation-plan.md``.
    """
    slope, intercept, _ridge = calibration_slope_detail(y, p)
    return slope, intercept


def calibration_slope_detail(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """``(slope, intercept, ridge)`` for the logistic recalibration of ``logit(p)``.

    The third value is the L2 penalty that was needed to make the fit exist. On a clean problem
    it is ``1e-6`` and can be ignored; anything larger says the scores did not span the risk
    range honestly (saturation, a coarse isotonic step map, or a thin subgroup), and the slope
    printed alongside it is correspondingly a shrunk estimate rather than the MLE.
    """
    z = logit(np.asarray(p, dtype="float64"))
    y = np.asarray(y, dtype="float64")
    if y.size < 5 or np.unique(y).size < 2 or not np.isfinite(z).all():
        return float("nan"), float("nan"), float("nan")
    if float(np.max(z) - np.min(z)) < 1e-9:
        # Every score identical: there is no risk scale to calibrate.
        return float("nan"), float("nan"), float("nan")
    slope, intercept, ridge = _fit_bounded_logistic_1d(z, y, max_coef=25.0)
    if not (np.isfinite(slope) and np.isfinite(intercept)):
        return float("nan"), float("nan"), ridge
    return slope, intercept, ridge


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    """Bin-level data for a reliability diagram: predicted mean, observed rate, count."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([0.0, 1.0])
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
    rows = []
    for b in range(edges.size - 1):
        mask = idx == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": b,
                "n": int(mask.sum()),
                "predicted_mean": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
                "gap": float(p[mask].mean() - y[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calibrators
# ---------------------------------------------------------------------------


@dataclass
class TemperatureScaler:
    """Single-parameter scaling of logits: ``sigmoid(logit(p) / T)``.

    Fitted by minimising negative log-likelihood on the calibration split. It preserves the
    ranking exactly (so AUROC cannot change), which is the point: it fixes the *scale* of risk
    without touching discrimination, and it needs one degree of freedom, so it is safe on a
    modest calibration set.
    """

    temperature: float = 1.0

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        z = logit(np.asarray(scores, dtype="float64"))
        target = np.asarray(y, dtype="float64")
        if z.size == 0 or len(np.unique(target)) < 2:
            return self

        def nll(log_t: float) -> float:
            # The map applied at serving time is ``sigmoid(z / T)``, so the parameter optimised
            # here is ``-log_t``. Getting this sign right matters: with the inverse convention a
            # temperature that was fitted to soften over-confident scores instead sharpens them.
            p = np.clip(sigmoid(z * np.exp(-log_t)), _EPS, 1 - _EPS)
            return -float(np.mean(target * np.log(p) + (1 - target) * np.log(1 - p)))

        result = minimize_scalar(nll, bounds=(-4.0, 4.0), method="bounded")
        self.temperature = float(np.exp(result.x)) if result.success else 1.0
        # temperature < 1 sharpens; guard so a degenerate fit cannot produce an extreme map.
        self.temperature = float(np.clip(self.temperature, 0.05, 20.0))
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        return sigmoid(logit(np.asarray(scores, dtype="float64")) / self.temperature)


@dataclass
class PlattScaler:
    """Logistic recalibration of the model's own logits (parametric, 2 parameters)."""

    slope: float = 1.0
    intercept: float = 0.0

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "PlattScaler":
        z = logit(np.asarray(scores, dtype="float64"))
        target = np.asarray(y, dtype="float64")
        if z.size == 0 or np.unique(target).size < 2:
            return self
        slope, intercept = _fit_logistic_1d(z, target, ridge=1e-3)
        if np.isfinite(slope) and np.isfinite(intercept):
            self.slope = slope
            self.intercept = intercept
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        return sigmoid(self.slope * logit(np.asarray(scores, dtype="float64")) + self.intercept)


@dataclass
class IsotonicScaler:
    """Non-parametric monotone map. Most expressive, but needs the largest calibration set and
    its step function is why slope is reported separately: monotonicity guarantees AUROC
    preservation while the *scale* fix is what we are buying."""

    _f: Callable[[np.ndarray], np.ndarray] | None = None
    knots: tuple[list[float], list[float]] | None = None

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "IsotonicScaler":
        from sklearn.isotonic import IsotonicRegression

        x = np.asarray(scores, dtype="float64")
        target = np.asarray(y, dtype="float64")
        if x.size < 20 or len(np.unique(target)) < 2:
            self._f = lambda v: np.clip(np.asarray(v, dtype="float64"), 0.0, 1.0)
            return self
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
        iso.fit(x, target)
        # Keep the breakpoints so the fitted map survives a JSON round trip. The Lambda bundle is
        # a plain dict; a closure cannot be serialised, and without the knots an isotonic choice
        # would silently degrade to identity at deploy time.
        self.knots = (
            [float(v) for v in np.asarray(iso.X_thresholds_, dtype="float64")],
            [float(v) for v in np.asarray(iso.y_thresholds_, dtype="float64")],
        )
        self._f = lambda v: np.asarray(iso.predict(np.clip(np.asarray(v, dtype="float64"), 0.0, 1.0)), dtype="float64")
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        if self._f is None:
            return np.asarray(scores, dtype="float64")
        return np.clip(self._f(np.asarray(scores, dtype="float64")), _EPS, 1 - _EPS)


def apply_isotonic_knots(x: float, knots: Sequence[Sequence[float]]) -> float:
    """Piecewise-linear interpolation over ``(x_thresholds, y_thresholds)`` with clipped ends.

    Mirrors ``sklearn.isotonic`` evaluation semantics closely enough for serving, and it is the
    only way an isotonic calibrator can be restored from a JSON bundle.
    """
    xs = np.asarray(knots[0], dtype="float64")
    ys = np.asarray(knots[1], dtype="float64")
    if xs.size == 0:
        return float(np.clip(x, _EPS, 1 - _EPS))
    return float(np.clip(float(np.interp(x, xs, ys)), _EPS, 1 - _EPS))


@dataclass
class CalibrationBundle:
    """A fitted map plus the evidence for why it was chosen."""

    name: str
    transform: Callable[[np.ndarray], np.ndarray]
    params: dict[str, float] = field(default_factory=dict)
    fit_metrics: dict[str, float] = field(default_factory=dict)
    extra: dict[str, object] = field(default_factory=dict)

    def apply(self, scores: np.ndarray | Sequence[float]) -> np.ndarray:
        return np.asarray(self.transform(np.asarray(scores, dtype="float64")), dtype="float64")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "params": self.params,
            "fit_metrics": self.fit_metrics,
        }
        payload.update(self.extra)
        return payload


def _identity(scores: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(scores, dtype="float64"), _EPS, 1 - _EPS)


def select_calibrator(
    scores: np.ndarray,
    y: np.ndarray,
    *,
    candidates: Iterable[str] = ("identity", "temperature", "platt", "isotonic"),
    min_slope: float = 0.8,
    max_slope: float = 1.2,
    tie_margin: float = 0.002,
) -> CalibrationBundle:
    """Fit each family on the calibration split and pick the best by Brier.

    Selection rule, in order:
    1. reject any candidate whose post-fit calibration slope falls outside ``min_slope`` /
       ``max_slope`` (a map that fits Brier but leaves the risk scale distorted is useless);
    2. among survivors, prefer the lowest Brier;
    3. when two candidates are within ``tie_margin`` of each other, prefer the simpler family,
       which is the order of ``candidates``.
    """
    scores = np.asarray(scores, dtype="float64")
    y = np.asarray(y, dtype="float64")
    fallback = CalibrationBundle("identity", _identity, {}, {"brier": brier_score(y, scores)})
    if scores.size == 0:
        return fallback

    # Selection is done on an internal fit/check split. Without it isotonic always wins: a
    # monotone map fitted on a set is by construction perfectly calibrated on that same set,
    # so scoring the choice on the fitting data rewards the most over-fitting candidate.
    if scores.size >= 400 and len(np.unique(y)) == 2:
        order_idx = np.arange(scores.size)
        rng = np.random.default_rng(0)
        rng.shuffle(order_idx)
        half = scores.size // 2
        fit_idx, check_idx = order_idx[:half], order_idx[half:]
        split_note = 1.0
    else:
        fit_idx = check_idx = np.arange(scores.size)
        split_note = 0.0

    def build(name: str) -> CalibrationBundle | None:
        if name == "identity":
            mapped_check = np.clip(scores[check_idx], _EPS, 1 - _EPS)
            return CalibrationBundle(
                "identity",
                _identity,
                {},
                {
                    "brier": brier_score(y[check_idx], mapped_check),
                    "ece": expected_calibration_error(y[check_idx], mapped_check),
                    "slope": float("nan"),
                    "intercept": float("nan"),
                    "nested_split": split_note,
                },
            )
        scaler = _new_scaler(name)
        if scaler is None:
            return None
        scaler.fit(scores[fit_idx], y[fit_idx])  # type: ignore[operator]
        mapped_check = np.asarray(scaler(scores[check_idx]), dtype="float64")  # type: ignore[operator]
        slope, intercept = calibration_slope_intercept(y[check_idx], mapped_check)
        params = {
            k: float(v)
            for k, v in getattr(scaler, "__dict__", {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not k.startswith("_")
        }
        extra: dict[str, object] = {}
        knots = getattr(scaler, "knots", None)
        if knots:
            extra["knots"] = {"x": [float(v) for v in knots[0]], "y": [float(v) for v in knots[1]]}
        # The deployed map is refitted on the whole calibration split; the metrics above stay
        # honest because they were measured on the held-out half only.
        final = _new_scaler(name)
        assert final is not None
        final.fit(scores, y)  # type: ignore[operator]
        return CalibrationBundle(
            name,
            lambda v, s=final: np.asarray(s(v), dtype="float64"),  # type: ignore[operator]
            params,
            {
                "brier": brier_score(y[check_idx], mapped_check),
                "ece": expected_calibration_error(y[check_idx], mapped_check),
                "slope": slope,
                "intercept": intercept,
                "brier_in_sample": brier_score(y, np.asarray(final(scores), dtype="float64")),  # type: ignore[operator]
                "nested_split": split_note,
            },
            extra=extra,
        )

    best: tuple[float, int, CalibrationBundle] | None = None
    for order, name in enumerate(candidates):
        bundle = build(name)
        if bundle is None:
            continue
        slope = bundle.fit_metrics.get("slope", float("nan"))
        if (
            bundle.name != "identity"
            and np.isfinite(slope)
            and not (min_slope <= slope <= max_slope)
        ):
            continue
        key = bundle.fit_metrics.get("brier", float("inf"))
        if best is None or key < best[0] - tie_margin or (abs(key - best[0]) <= tie_margin and order < best[1]):
            best = (key, order, bundle)

    return best[2] if best is not None else fallback


def _new_scaler(name: str) -> TemperatureScaler | PlattScaler | IsotonicScaler | None:
    if name == "temperature":
        return TemperatureScaler()
    if name == "platt":
        return PlattScaler()
    if name == "isotonic":
        return IsotonicScaler()
    return None


def calibration_report(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """The metric bundle emitted for every model, keyed to ``docs/evaluation-plan.md``."""
    slope, intercept, ridge = calibration_slope_detail(y, p)
    return {
        "brier": brier_score(y, p),
        "expected_calibration_error": expected_calibration_error(y, p, n_bins),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "calibration_slope_ridge": ridge,
        "abs_calibration_intercept": abs(intercept) if np.isfinite(intercept) else float("nan"),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def group_calibration_report(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray | Iterable[object],
    n_bins: int = 10,
) -> list[dict[str, float | str | int]]:
    """Per-subgroup calibration. A pooled slope of 1.0 can hide 0.6 and 1.4 in two groups."""
    keys = np.asarray(list(groups), dtype=object)
    # ``pd_unique`` labels the NaN/None cohort as ``"__missing__"``; matching that label back with
    # ``keys == g`` selects nothing, so the missing demographic would silently vanish from the
    # fairness audit. Route it to the NaN mask instead.
    is_missing = pd.isna(keys)
    rows: list[dict[str, float | str | int]] = []
    for g in pd_unique(keys):
        mask = is_missing if g == "__missing__" else (keys == g)
        if mask.sum() == 0:
            continue
        report = calibration_report(np.asarray(y)[mask], np.asarray(p)[mask], n_bins)
        rows.append(
            {
                "group": str(g),
                "n": int(mask.sum()),
                "positives": int(np.asarray(y)[mask].sum()),
                **report,
            }
        )
    return rows


def pd_unique(values: np.ndarray) -> list[object]:
    """Deterministic unique values, treating NaN as its own labelled group."""
    import pandas as pd

    series = pd.Series(values, dtype="object")
    out = [v for v in series.dropna().unique().tolist()]
    if series.isna().any():
        out.append("__missing__")
    return sorted(out, key=str)
