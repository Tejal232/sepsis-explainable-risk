"""Explanations that survive a clinician reading them.

Three attribution paths behind one interface, chosen by what is installed and what the model
is, because a demo that errors when ``shap`` is unavailable is not a demo:

1. TreeSHAP (exact) for tree boosters when the ``shap`` extra is present.
2. Integrated gradients for the PyTorch sequence model.
3. A deterministic signed-perturbation attribution as the universal fallback, which is slower
   per row than SHAP but well-defined, model-agnostic, and dependency-free.

Attribution values are converted to *reason codes* through :data:`REASON_LABELS`, so the API
returns "lactate rising 0.42 mmol/L per hour over 6 h" rather than "feature_41".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "REASON_LABELS",
    "Reason",
    "attributions",
    "top_reasons",
    "reason_text",
    "integrated_gradients",
    "signed_perturbation_attribution",
    "faithfulness_check",
    "stability_check",
    "direction_report",
]


@dataclass(frozen=True)
class Reason:
    """One clinician-facing explanation line."""

    column: str
    label: str
    unit: str
    value: float
    effect: float
    direction: str  # "raises" | "lowers"
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: ``feature column -> (clinician label, unit, direction indicating higher risk)``.
#: Anything absent falls back to a prettified column name with no unit.
REASON_LABELS: dict[str, tuple[str, str, str]] = {
    "lactate": ("Lactate", "mmol/L", "higher"),
    "lactate_slope_6h": ("Lactate trend (6 h)", "mmol/L per hour", "higher"),
    "lactate_max_6h": ("Peak lactate (6 h)", "mmol/L", "higher"),
    "lactate_slope_24h": ("Lactate trend (24 h)", "mmol/L per hour", "higher"),
    "map_mmhg": ("Mean arterial pressure", "mmHg", "lower"),
    "map_min_6h": ("Nadir MAP (6 h)", "mmHg", "lower"),
    "map_slope_6h": ("MAP trend (6 h)", "mmHg per hour", "lower"),
    "heart_rate": ("Heart rate", "bpm", "higher"),
    "heart_rate_slope_6h": ("Heart-rate trend (6 h)", "bpm per hour", "higher"),
    "respiratory_rate": ("Respiratory rate", "breaths/min", "higher"),
    "respiratory_rate_max_6h": ("Peak respiratory rate (6 h)", "breaths/min", "higher"),
    "spo2": ("Oxygen saturation", "%", "lower"),
    "spo2_min_6h": ("Nadir SpO2 (6 h)", "%", "lower"),
    "pf_ratio": ("PaO2/FiO2 ratio", "mmHg", "lower"),
    "temperature_c": ("Temperature", "degC", "higher"),
    "gcs": ("Glasgow Coma Scale", "points", "lower"),
    "creatinine": ("Creatinine", "mg/dL", "higher"),
    "creatinine_slope_24h": ("Creatinine trend (24 h)", "mg/dL per hour", "higher"),
    "urine_output_ml_hr": ("Urine output", "mL/hr", "lower"),
    "bilirubin": ("Total bilirubin", "mg/dL", "higher"),
    "platelets": ("Platelets", "x1000/uL", "lower"),
    "wbc": ("White cell count", "x1000/uL", "higher"),
    "inr": ("INR", "ratio", "higher"),
    "sofa_total": ("SOFA score", "points", "higher"),
    "sofa_total_delta": ("SOFA rise from baseline", "points", "higher"),
    "sofa_cardiovascular": ("SOFA cardiovascular", "points", "higher"),
    "sofa_respiration": ("SOFA respiration", "points", "higher"),
    "sofa_renal": ("SOFA renal", "points", "higher"),
    "sofa_coagulation": ("SOFA coagulation", "points", "higher"),
    "sofa_cns": ("SOFA CNS", "points", "higher"),
    "vasopressor_equiv": ("Vasopressor-equivalent dose", "ug/kg/min", "higher"),
    "ventilated": ("Mechanical ventilation", "flag", "higher"),
    "hour_of_stay": ("Hours since ICU admission", "hours", "unknown"),
    "age": ("Age", "years", "higher"),
    "elixhauser_score": ("Comorbidity burden", "points", "higher"),
}

#: Columns whose SHAP direction is checked against clinical expectation by
#: :func:`direction_report`. A disagreement is reported, not hidden.
EXPECTED_DIRECTIONS: dict[str, str] = {
    "lactate": "positive",
    "lactate_slope_6h": "positive",
    "bilirubin": "positive",
    "creatinine": "positive",
    "heart_rate": "positive",
    "respiratory_rate": "positive",
    "inr": "positive",
    "sofa_total": "positive",
    "map_mmhg": "negative",
    "spo2": "negative",
    "platelets": "negative",
    "gcs": "negative",
    "urine_output_ml_hr": "negative",
}


def _label_for(column: str) -> tuple[str, str, str]:
    if column in REASON_LABELS:
        return REASON_LABELS[column]
    pretty = column.replace("_slope_", " trend (").replace("_min_", " nadir (").replace("_max_", " peak (")
    for suffix in ("_6h", "_12h", "_24h"):
        pretty = pretty.replace(suffix, f" over {suffix[1:-1]} h")
    return (pretty.replace("_", " ").strip().capitalize(), "", "unknown")


def _baseline(frame: pd.DataFrame) -> np.ndarray:
    """Background used by attribution: the cohort median row, which is interpretable."""
    return frame.median(numeric_only=True).to_numpy("float64")


def attributions(
    model: Any,
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    method: str = "auto",
    max_rows: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Return an ``(n_rows, n_features)`` signed effect matrix against the median background.

    ``method`` selects a path explicitly (``"shap"``, ``"perturbation"``, ``"coefficients"``);
    ``"auto"`` degrades in that order, preferring the cheapest exact method available.
    """
    x = frame.reindex(columns=columns).fillna(0.0).to_numpy("float64")[:max_rows]
    sample = np.arange(len(x))
    rng = np.random.default_rng(seed)
    if sample.size > 64:  # subsample the background for speed, deterministic seed
        sample = rng.choice(sample, size=64, replace=False)
    background = x[sample]

    if method in ("auto", "shap"):
        tree_values = _shap_tree(model, x, background)
        if tree_values is not None:
            return tree_values

    if method in ("auto", "coefficients") and hasattr(model, "coef_"):
        try:
            coef = np.asarray(model.coef_(), dtype="float64").ravel()
            if coef.size == x.shape[1]:
                return (x - background.mean(axis=0)) * coef
        except Exception:  # pragma: no cover - model without linear coefficients
            pass

    return signed_perturbation_attribution(
        lambda rows: _predict_any(model, rows), x, background.mean(axis=0), columns=columns
    )


def _predict_any(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        out = np.asarray(model.predict_proba(x), dtype="float64")
        return out[:, 1] if out.ndim == 2 and out.shape[1] == 2 else out.ravel()
    if hasattr(model, "predict"):
        return np.asarray(model.predict(x), dtype="float64").ravel()
    raise TypeError(f"unsupported model type: {type(model)!r}")


def _shap_tree(model: Any, x: np.ndarray, background: np.ndarray) -> np.ndarray | None:
    """Exact TreeSHAP when the booster is a tree model and shap is importable."""
    try:
        import shap  # type: ignore
    except ImportError:
        return None
    try:
        booster = model.native_booster() if hasattr(model, "native_booster") else model
        explainer = shap.TreeExplainer(booster, data=background)  # type: ignore[attr-defined]
        values = explainer.shap_values(x, check_additivity=False)  # type: ignore[operator]
        if isinstance(values, list):
            values = values[-1]
        return np.asarray(values, dtype="float64")
    except Exception:
        return None


def signed_perturbation_attribution(
    predict: Any,
    x: np.ndarray,
    baseline: np.ndarray,
    columns: Sequence[str],
    *,
    max_columns: int = 48,
) -> np.ndarray:
    """Signed single-feature drop effect: ``f(x) - f(x with column j set to baseline)``.

    Positive means the feature's actual value pushes risk up relative to a typical patient.
    This is a marginal contribution, not a Shapley value: features correlated with each other
    will each claim part of the same signal, which is stated in the report rather than hidden.
    """
    x = np.asarray(x, "float64")
    baseline = np.asarray(baseline, "float64")
    out = np.zeros_like(x)
    order = list(columns)[: x.shape[1]]
    for j, _name in enumerate(order[:max_columns]):
        perturbed = x.copy()
        perturbed[:, j] = baseline[j]
        out[:, j] = predict(x) - predict(perturbed)
    return out


def integrated_gradients(
    model: Any,
    sequences: np.ndarray,
    statics: np.ndarray,
    baseline: np.ndarray | None = None,
    *,
    steps: int = 32,
) -> np.ndarray:
    """Attribution over the channel dimension for the torch sequence model.

    Returns ``(n_rows, n_channels)``: hour-level detail is aggregated away deliberately, since
    clinicians act on "lactate is high and rising", not on "the value at hour 11".
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("integrated_gradients requires torch") from exc
    model.eval()
    seq = torch.tensor(np.asarray(sequences, "float32"))
    stat = torch.tensor(np.asarray(statics, "float32"))
    base = torch.zeros_like(seq) if baseline is None else torch.tensor(np.asarray(baseline, "float32"))
    grads = torch.zeros_like(seq)
    with torch.no_grad():
        pass
    for i in range(steps):
        alpha = (i + 0.5) / steps
        interp = (base + alpha * (seq - base)).clone().requires_grad_(True)
        out = model(interp, stat).sum()
        out.backward()
        assert interp.grad is not None
        grads += interp.grad.detach()
    avg = grads / steps
    return ((seq - base) * avg).mean(dim=1).cpu().numpy().astype("float64")


def top_reasons(
    row: pd.Series | np.ndarray,
    row_attr: np.ndarray,
    columns: Sequence[str],
    *,
    k: int = 5,
) -> list[Reason]:
    """Rank the strongest effects and render them as clinician-readable reasons."""
    values = row if isinstance(row, np.ndarray) else pd.to_numeric(row, errors="coerce").fillna(0).to_numpy("float64")
    order = np.argsort(-np.abs(row_attr))[:k]
    reasons: list[Reason] = []
    for idx in order:
        column = columns[idx]
        label, unit, risk_direction = _label_for(column)
        effect = float(row_attr[idx])
        value = float(values[idx]) if idx < len(values) else float("nan")
        verb = "raises" if effect > 0 else "lowers"
        text = (
            f"{label} {value:.2f}{(' ' + unit) if unit else ''} {verb} estimated risk by "
            f"{abs(effect) * 100:.1f} percentage points relative to a typical patient"
        )
        reasons.append(
            Reason(column=column, label=label, unit=unit, value=value, effect=effect, direction=verb, text=text)
        )
    return reasons


def reason_text(reasons: Sequence[Reason]) -> str:
    """One-sentence narrative for the dashboard. No diagnostic language is produced here."""
    if not reasons:
        return "No dominant physiologic driver identified; review the trend charts directly."
    return "; ".join(r.text for r in reasons[:3]) + "."


def faithfulness_check(
    predict: Any,
    x: np.ndarray,
    values: np.ndarray,
    *,
    k: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Masking top-k attributed features must move the score more than masking k random ones."""
    rng = np.random.default_rng(seed)
    base = predict(x)
    top = np.argsort(-np.abs(values), axis=1)[:, :k]
    rand = np.stack([rng.choice(x.shape[1], size=k, replace=False) for _ in range(x.shape[0])])

    def mask_drop(idx: np.ndarray) -> float:
        perturbed = x.copy()
        rows = np.arange(perturbed.shape[0])[:, None]
        perturbed[rows, idx] = 0.0
        return float(np.mean(np.abs(base - predict(perturbed))))

    return {
        "mean_abs_drop_top_k": mask_drop(top),
        "mean_abs_drop_random_k": mask_drop(rand),
        "faithfulness_ratio": (
            mask_drop(top) / mask_drop(rand) if mask_drop(rand) > 0 else float("inf")
        ),
    }


def stability_check(
    predict: Any,
    x: np.ndarray,
    values: np.ndarray,
    *,
    noise_sd: float = 0.05,
    seed: int = 0,
) -> float:
    """Mean Spearman correlation of attribution vectors under small feature jitter."""
    rng = np.random.default_rng(seed)
    scale = np.maximum(np.std(x, axis=0), 1e-6)
    jittered = x + rng.normal(0, noise_sd, size=x.shape) * scale
    recomputed = signed_perturbation_attribution(predict, jittered, x.mean(axis=0), columns=range(x.shape[1]))
    from scipy.stats import spearmanr

    corrs = [
        spearmanr(a, b).correlation for a, b in zip(values, recomputed, strict=False) if np.std(a) > 0
    ]
    return float(np.nanmean(corrs)) if corrs else float("nan")


def direction_report(values: np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    """Mean signed effect per feature, flagged against clinical expectation."""
    rows = []
    for j, column in enumerate(columns):
        if j >= values.shape[1]:
            break
        mean_effect = float(np.mean(values[:, j]))
        observed = "positive" if mean_effect > 0 else "negative" if mean_effect < 0 else "zero"
        expected = EXPECTED_DIRECTIONS.get(column)
        rows.append(
            {
                "column": column,
                "mean_effect": mean_effect,
                "expected_direction": expected or "unspecified",
                "agrees": "" if expected is None else str(observed == expected),
            }
        )
    return pd.DataFrame(rows)
