"""Sepsis Explainable Risk: calibrated, fairness-audited ICU sepsis-onset decision support.

Public surface used by scripts, the API, and the tests::

    from sepsis_risk import load_settings, synthetic_stays, build_cohort, temporal_split
    from sepsis_risk import build_feature_frame, split_features
    from sepsis_risk import select_calibrator, calibration_report
    from sepsis_risk import utility_report, choose_threshold, equity_report

Scope: clinical decision support. This package does not diagnose sepsis, does not order
treatment, and is not a medical device.
"""

from __future__ import annotations

from .config import (
    LEAKAGE_BLACKLIST,
    PLAUSIBLE_RANGES,
    SUCCESS_TARGETS,
    FeatureSpec,
    Settings,
    load_settings,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "Settings",
    "load_settings",
    "SUCCESS_TARGETS",
    "LEAKAGE_BLACKLIST",
    "PLAUSIBLE_RANGES",
    "FeatureSpec",
]

# Lazily re-exported so importing the package stays cheap in the Lambda image.
_LAZY = {
    "synthetic_stays": ("cohort", "synthetic_stays"),
    "build_cohort": ("cohort", "build_cohort"),
    "temporal_split": ("cohort", "temporal_split"),
    "CohortResult": ("cohort", "CohortResult"),
    "build_feature_frame": ("features", "build_feature_frame"),
    "split_features": ("features", "split_features"),
    "FeaturePrep": ("features", "FeaturePrep"),
    "LabelConfig": ("labels", "LabelConfig"),
    "make_patient_hour_matrix": ("labels", "make_patient_hour_matrix"),
    "add_sofa_columns": ("labels", "add_sofa_columns"),
    "select_calibrator": ("calibration", "select_calibrator"),
    "calibration_report": ("calibration", "calibration_report"),
    "expected_calibration_error": ("calibration", "expected_calibration_error"),
    "utility_report": ("utility", "utility_report"),
    "choose_threshold": ("utility", "choose_threshold"),
    "decision_curve": ("utility", "decision_curve"),
    "equity_report": ("fairness", "equity_report"),
    "subgroup_table": ("fairness", "subgroup_table"),
    "top_reasons": ("shap_explain", "top_reasons"),
}


def __getattr__(name: str):  # pragma: no cover - import machinery
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(f"{__name__}.{module}"), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
