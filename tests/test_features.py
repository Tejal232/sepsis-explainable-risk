"""Point-in-time feature construction and the future-perturbation invariance check.

``sepsis_risk/features.py`` documents that the real leakage guard is: perturb the *future* and
confirm the features at an earlier hour do not move. That is asserted here on the trailing-window
engine, plus the imputer, the serving-side normaliser, and the range-rejection behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_risk.features import (
    FeaturePrep,
    add_trend_features,
    observations_to_hourly,
    serving_features,
)


# ---------------------------------------------------------------------------
# Trailing windows are strictly backward-looking
# ---------------------------------------------------------------------------


def _single_stay_frame():
    hours = np.arange(0, 16, dtype=float)
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"stay_id": ["A"] * len(hours), "hour": hours, "heart_rate": 80 + rng.normal(0, 5, len(hours))}
    )


def test_trend_features_are_invariant_to_future_perturbation():
    """Changing observations after hour H must not alter any trailing feature at hours < H."""
    base = _single_stay_frame()
    before = add_trend_features(base, columns=("heart_rate",), windows=(6,))

    cut = 10
    tampered = base.copy()
    tampered.loc[tampered["hour"] >= cut, "heart_rate"] += 60.0  # a huge change in the future
    after = add_trend_features(tampered, columns=("heart_rate",), windows=(6,))

    trend_cols = [c for c in before.columns if c.endswith(("_min_6h", "_max_6h", "_mean_6h", "_slope_6h"))]
    early = before["hour"] < cut
    assert before.loc[early, trend_cols].equals(after.loc[early, trend_cols])
    # Sanity: the tampered rows themselves DID change, so the guard above was not vacuous.
    assert not before.loc[~early, "heart_rate_max_6h"].equals(after.loc[~early, "heart_rate_max_6h"])


def test_slope_is_a_trailing_difference():
    frame = pd.DataFrame({"stay_id": ["A"] * 4, "hour": [0, 1, 2, 3], "lactate": [1.0, 2.0, 3.0, 4.0]})
    out = add_trend_features(frame, columns=("lactate",), windows=(2,))
    # slope_2h = (x_t - x_{t-2}) / 2 = (4-2)/2 at hour 3.
    assert out["lactate_slope_2h"].iloc[-1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Imputer fitted on train only, with per-column missingness indicators
# ---------------------------------------------------------------------------


def test_feature_prep_imputes_with_median_and_flags_missingness():
    train = pd.DataFrame({"lactate": [1.0, 2.0, 3.0, 4.0], "creatinine": [1.0, np.nan, np.nan, 5.0]})
    prep = FeaturePrep().fit(train)
    assert prep.medians["lactate"] == pytest.approx(2.5)

    new = pd.DataFrame({"lactate": [np.nan, 6.0], "creatinine": [np.nan, np.nan]})
    out = prep.transform(new)
    assert out["lactate"].tolist() == [2.5, 6.0]
    assert out["miss::lactate"].tolist() == [1.0, 0.0]
    assert out["miss::creatinine"].tolist() == [1.0, 1.0]


def test_feature_prep_coerces_non_finite_median_to_zero():
    prep = FeaturePrep().fit(pd.DataFrame({"x": [np.nan, np.nan]}))
    assert prep.medians["x"] == 0.0


def test_feature_prep_dict_roundtrip():
    prep = FeaturePrep().fit(pd.DataFrame({"a": [1.0, 3.0]}))
    restored = FeaturePrep.from_dict(prep.to_dict())
    assert restored.columns == prep.columns and restored.medians == prep.medians


# ---------------------------------------------------------------------------
# Serving-side normalisation and range rejection
# ---------------------------------------------------------------------------


def test_observations_to_hourly_rejects_implausible_values():
    out = observations_to_hourly("S1", [{"hour": 0, "heart_rate": 999, "lactate": -5.0}])
    assert np.isnan(out.loc[out["hour"] == 0, "heart_rate"].iloc[0])
    assert np.isnan(out.loc[out["hour"] == 0, "lactate"].iloc[0])


def test_observations_to_hourly_fills_the_grid_forward():
    out = observations_to_hourly(
        "S1", [{"hour": 0, "heart_rate": 90.0}, {"hour": 2, "heart_rate": 100.0}], max_gap_hours=6
    )
    assert out["hour"].tolist() == [0.0, 1.0, 2.0]
    assert out.loc[out["hour"] == 1, "heart_rate"].iloc[0] == pytest.approx(90.0)


def test_observations_to_hourly_requires_an_hour_field():
    with pytest.raises(ValueError):
        observations_to_hourly("S1", [{"heart_rate": 90.0}])


# ---------------------------------------------------------------------------
# Full serving path produces an aligned, finite feature row
# ---------------------------------------------------------------------------


def test_serving_features_returns_aligned_finite_row(fitted_prep):
    demographics = {"age": 66.0, "sex": "M", "admission_category": "MEDICAL", "elixhauser_score": 3.0, "prior_icu_days": 0.0}
    # 26 hours of complete observations so even the 24 h trend windows are fully populated.
    obs = [
        {
            "hour": h, "heart_rate": 88 + h, "map_mmhg": 76 - h, "lactate": 1.5 + 0.1 * h,
            "respiratory_rate": 18, "spo2": 97, "temperature_c": 36.9, "gcs": 15,
            "creatinine": 1.1, "bilirubin": 0.8, "platelets": 200, "wbc": 9, "inr": 1.1,
            "pf_ratio": 380, "urine_output_ml_hr": 120,
        }
        for h in range(26)
    ]
    row, missing, degraded = serving_features("S1", demographics, obs, fitted_prep)
    assert row.shape == (2 * len(fitted_prep.columns),)
    assert np.isfinite(row).all()
    assert isinstance(missing, list)
    # A complete record is not reported as degraded.
    assert degraded is False


def test_serving_features_flags_degraded_on_sparse_input(fitted_prep):
    demographics = {"age": 66.0, "sex": "M", "admission_category": "MEDICAL"}
    row, missing, degraded = serving_features("S1", demographics, [{"hour": 0}], fitted_prep)
    assert degraded is True
    assert len(missing) > 0
