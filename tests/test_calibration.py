"""Calibration metrics verified against known inputs.

The deliverable of the project is calibration, so the numbers have to be checkable by hand.
Brier and ECE are asserted on closed-form cases; slope/intercept are asserted on data generated
from a *known* log-odds relationship so the recovered slope must sit near the truth; the scaler
families are checked for ranking preservation, range, and improvement over the raw scores.
"""

from __future__ import annotations

import numpy as np
import pytest

from sepsis_risk.calibration import (
    IsotonicScaler,
    PlattScaler,
    TemperatureScaler,
    apply_isotonic_knots,
    brier_score,
    calibration_report,
    calibration_slope_intercept,
    expected_calibration_error,
    group_calibration_report,
    logit,
    reliability_curve,
    select_calibrator,
    sigmoid,
)


def _well_calibrated(n=8000, seed=3):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    y = (rng.uniform(size=n) < p).astype("float64")
    return y, p


# ---------------------------------------------------------------------------
# logit / sigmoid
# ---------------------------------------------------------------------------


def test_sigmoid_and_logit_are_inverse_on_interiors():
    z = np.array([-3.0, -0.5, 0.0, 0.7, 4.0])
    np.testing.assert_allclose(logit(sigmoid(z)), z, rtol=1e-6, atol=1e-6)


def test_sigmoid_is_symmetric_and_bounded():
    z = np.array([-8.0, 0.0, 8.0])
    assert sigmoid(0.0) == pytest.approx(0.5)
    np.testing.assert_allclose(sigmoid(z) + sigmoid(-z), np.ones(3), atol=1e-12)
    assert ((sigmoid(z) > 0) & (sigmoid(z) < 1)).all()


def test_logit_clips_endpoints_to_finite_values():
    assert np.isfinite(logit(np.array([0.0, 1.0]))).all()


# ---------------------------------------------------------------------------
# Brier and ECE on closed-form cases
# ---------------------------------------------------------------------------


def test_brier_score_matches_manual_mse():
    assert brier_score(np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])) == pytest.approx(0.5)
    assert brier_score(np.array([0, 1]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert np.isnan(brier_score(np.array([]), np.array([])))


def test_expected_calibration_error_is_zero_when_bin_means_agree():
    p = np.full(100, 0.5)
    y = np.array([1.0] * 50 + [0.0] * 50)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_expected_calibration_error_is_the_gap_for_a_constant_overconfident_score():
    p = np.full(200, 0.9)
    y = np.zeros(200)
    # All scores collapse to one bin: ECE is exactly the mean prediction minus observed rate.
    assert expected_calibration_error(y, p) == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Calibration slope / intercept
# ---------------------------------------------------------------------------


def test_calibration_slope_recovers_a_well_calibrated_model():
    y, p = _well_calibrated()
    slope, intercept = calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.15)
    assert abs(intercept) < 0.2


def test_calibration_slope_is_below_one_for_an_overconfident_model():
    rng = np.random.default_rng(11)
    p = np.where(rng.uniform(size=6000) < 0.5, 0.02, 0.98)  # extreme, confident scores
    z = logit(p)
    y = (rng.uniform(size=len(p)) < sigmoid(0.5 * z)).astype("float64")  # true slope is 0.5
    slope, _ = calibration_slope_intercept(y, p)
    assert 0.2 < slope < 0.8


def test_calibration_slope_is_undefined_for_degenerate_inputs():
    y, p = _well_calibrated(n=200)
    nan_slope, nan_intercept = calibration_slope_intercept(y, np.full(200, 0.4))
    assert np.isnan(nan_slope) and np.isnan(nan_intercept)
    assert np.isnan(calibration_slope_intercept(np.array([1.0, 0.0]), np.array([0.3, 0.7]))[0])


# ---------------------------------------------------------------------------
# Reliability curve and the report bundle
# ---------------------------------------------------------------------------


def test_reliability_curve_reports_counts_that_sum_to_the_sample():
    y, p = _well_calibrated(n=1200)
    curve = reliability_curve(y, p, n_bins=10)
    assert {"bin", "n", "predicted_mean", "observed_rate", "gap"} <= set(curve.columns)
    assert int(curve["n"].sum()) == 1200


def test_calibration_report_keys_and_aggregates():
    y, p = _well_calibrated(n=1500)
    rep = calibration_report(y, p)
    for key in ("brier", "expected_calibration_error", "calibration_slope", "calibration_intercept",
                "mean_predicted", "observed_rate"):
        assert key in rep
    assert rep["brier"] == pytest.approx(brier_score(y, p))
    assert rep["mean_predicted"] == pytest.approx(p.mean())
    assert rep["observed_rate"] == pytest.approx(y.mean())


# ---------------------------------------------------------------------------
# Scaler families
# ---------------------------------------------------------------------------


def test_temperature_scaler_softens_overconfidence_and_preserves_ranking():
    rng = np.random.default_rng(5)
    p = np.where(rng.uniform(size=4000) < 0.5, 0.03, 0.97)
    y = (rng.uniform(size=4000) < sigmoid(0.4 * logit(p))).astype("float64")
    scaler = TemperatureScaler().fit(p, y)
    out = scaler(p)
    assert scaler.temperature > 1.0  # it had to soften the extremes
    assert ((out > 0) & (out < 1)).all()
    np.testing.assert_array_equal(np.argsort(p), np.argsort(out))  # ranking untouched
    assert np.mean(np.abs(out - 0.5)) < np.mean(np.abs(p - 0.5))


def test_platt_scaler_fits_finite_parameters():
    y, p = _well_calibrated(n=2000)
    scaler = PlattScaler().fit(p, y)
    assert np.isfinite(scaler.slope) and np.isfinite(scaler.intercept)
    out = scaler(p)
    assert out.shape == p.shape and ((out > 0) & (out < 1)).all()


def test_isotonic_scaler_is_monotone_and_keeps_knots():
    y, p = _well_calibrated(n=1500)
    scaler = IsotonicScaler().fit(p, y)
    order = np.argsort(p)
    assert (np.diff(scaler(p)[order]) >= -1e-9).all()
    assert scaler.knots is not None and len(scaler.knots[0]) == len(scaler.knots[1])
    # Below 20 rows it degrades to a clipped identity rather than fitting a step map.
    small = IsotonicScaler().fit(np.array([0.2, 0.8]), np.array([0.0, 1.0]))
    np.testing.assert_allclose(small(np.array([0.3, 0.6])), np.array([0.3, 0.6]))


def test_apply_isotonic_knots_interpolates_and_clips():
    assert apply_isotonic_knots(0.4, [[0.0, 1.0], [0.0, 1.0]]) == pytest.approx(0.4)
    assert apply_isotonic_knots(0.4, [[0.0, 1.0], [0.2, 0.2]]) == pytest.approx(0.2)
    assert 0.0 <= apply_isotonic_knots(5.0, [[0.0, 1.0], [0.0, 1.0]]) <= 1.0


# ---------------------------------------------------------------------------
# Calibrator selection and grouped reporting
# ---------------------------------------------------------------------------


def test_select_calibrator_improves_brier_over_the_raw_scores():
    rng = np.random.default_rng(21)
    p = np.where(rng.uniform(size=1200) < 0.5, 0.04, 0.96)
    y = (rng.uniform(size=1200) < sigmoid(0.45 * logit(p))).astype("float64")
    bundle = select_calibrator(p, y)
    assert bundle.name in {"identity", "temperature", "platt", "isotonic"}
    assert brier_score(y, bundle.apply(p)) <= brier_score(y, p) + 1e-9


def test_select_calibrator_falls_back_to_identity_when_empty():
    bundle = select_calibrator(np.array([]), np.array([]))
    assert bundle.name == "identity"


def test_group_calibration_report_aggregates_each_cohort_including_missing():
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    p = np.array([0.7, 0.2, 0.6, 0.3, 0.8, 0.1])
    groups = np.array(["A", "A", "A", "B", "B", None], dtype=object)
    rows = {r["group"]: r for r in group_calibration_report(y, p, groups)}
    assert set(rows) == {"A", "B", "__missing__"}
    assert rows["A"]["n"] == 3 and rows["A"]["positives"] == 2
    assert rows["B"]["n"] == 2 and rows["B"]["positives"] == 1
    assert rows["__missing__"]["n"] == 1
