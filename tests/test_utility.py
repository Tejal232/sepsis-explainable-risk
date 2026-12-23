"""Clinical utility: net benefit, alert burden, and lead time on hand-computed inputs.

These are the numbers that decide whether a threshold is worth acting on, so they are checked
against values computed by hand from tiny deterministic frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_risk.utility import (
    alerts_per_100_bed_days,
    choose_threshold,
    confusion_at_threshold,
    decision_curve,
    lead_time_stats,
    lead_time_table,
    net_benefit,
    sensitivity_with_lead_time,
    stay_day_trigger_levels,
    treat_all_net_benefit,
    utility_report,
)


def test_net_benefit_counts_true_and_false_positives_per_patient():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    alert = np.array([True, True, True, False])
    # (2 TP - 1 FP) / 4 = 0.25, and tau = 0.5 is where the exchange weight is 1.
    assert net_benefit(y, alert, 0.5) == pytest.approx(0.25)
    assert net_benefit(y, alert, 0.2) == pytest.approx((2 - 0.25) / 4)


def test_treat_all_net_benefit_matches_prevalence_formula():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    assert treat_all_net_benefit(y, 0.5) == pytest.approx(0.0)
    assert treat_all_net_benefit(y, 0.25) == pytest.approx(0.5 - 0.5 * (0.25 / 0.75))
    assert np.isnan(treat_all_net_benefit(y, 0.0))


def test_confusion_at_threshold_is_exact():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    out = confusion_at_threshold(y, p, tau=0.5)
    assert (out["true_positives"], out["false_positives"], out["false_negatives"], out["true_negatives"]) == (1, 1, 1, 1)
    assert out["precision"] == pytest.approx(0.5)
    assert out["recall"] == pytest.approx(0.5)
    assert out["alert_rate"] == pytest.approx(0.5)


def test_decision_curve_sweeps_only_valid_thresholds():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.9, 0.1, 0.8, 0.4])
    curve = decision_curve(y, p, taus=[0.0, 0.5, 1.0, 0.7])
    assert set(curve["threshold"]) == {0.5, 0.7}  # 0 and 1 are excluded
    assert (curve["net_benefit_treat_none"] == 0.0).all()
    assert {"sensitivity", "specificity", "ppv", "alert_rate"} <= set(curve.columns)


def test_alert_burden_is_one_alert_per_stay_day_when_held():
    frame = pd.DataFrame(
        {"stay_id": ["S1"] * 6, "hour": list(range(6)), "p_calibrated": [0.9] * 6}
    )
    cells = stay_day_trigger_levels(frame)
    assert len(cells) == 1  # one stay-day
    assert alerts_per_100_bed_days(frame, tau=0.5) == pytest.approx(100.0)
    # Below threshold -> no alerts.
    frame["p_calibrated"] = 0.3
    assert alerts_per_100_bed_days(frame, tau=0.5) == pytest.approx(0.0)


def test_lead_time_and_actionable_sensitivity():
    rows = []
    for h in range(1, 9):
        rows.append({"stay_id": "A", "hour": h, "t_sep_hour": 10.0, "y": 0})
        rows.append({"stay_id": "B", "hour": h, "t_sep_hour": 10.0, "y": 0})
    matrix = pd.DataFrame(rows)
    # Stay A starts alerting at hour 5 (lead 5); stay B never alerts before onset.
    p = np.array([0.9 if (sid == "A" and hour >= 5) else 0.1 for sid, hour in zip(matrix["stay_id"], matrix["hour"], strict=False)])
    table = lead_time_table(matrix, p, tau=0.5)
    by_stay = table.set_index("stay_id")
    assert by_stay.loc["A", "detected"] and by_stay.loc["A", "lead_hours"] == pytest.approx(5.0)
    assert not by_stay.loc["B", "detected"]

    stats = lead_time_stats(table)
    assert stats["n_onsets"] == 2 and stats["n_detected"] == 1
    assert stats["median_lead_hours"] == pytest.approx(5.0)
    # Only A clears the 2-hour actionable-lead bar.
    assert sensitivity_with_lead_time(table, min_lead_hours=2.0) == pytest.approx(0.5)


def test_choose_threshold_picks_the_best_usable_operating_point():
    y = np.array([1.0, 1.0] + [0.0] * 10)
    p = np.array([0.9, 0.9] + [0.4] * 10)  # 0.5 is the first threshold that isolates the positives
    choice = choose_threshold(y, p, bed_days=len(y) / 24.0, taus=[0.1, 0.3, 0.5, 0.7, 0.9], max_alerts_per_100_bed_days=10_000)
    assert choice.maximised_subject_to_burden is True
    assert choice.tau == pytest.approx(0.5)
    assert choice.net_benefit == pytest.approx((2 - 0) / len(y))


def test_choose_threshold_falls_back_and_flags_when_budget_is_infeasible():
    y = np.array([1.0, 1.0] + [0.0] * 10)
    p = np.array([0.9, 0.9] + [0.8] * 10)  # everything alerts -> burden always breaches
    choice = choose_threshold(y, p, bed_days=len(y) / 24.0, taus=[0.1, 0.3, 0.5], max_alerts_per_100_bed_days=0.001)
    assert choice.maximised_subject_to_burden is False


def test_choose_threshold_rejects_non_positive_bed_days():
    with pytest.raises(ValueError):
        choose_threshold(np.array([1.0, 0.0]), np.array([0.6, 0.2]), bed_days=0.0)


def test_utility_report_bundles_the_expected_keys():
    matrix = pd.DataFrame(
        {
            "stay_id": ["A"] * 4,
            "hour": [1, 2, 3, 4],
            "t_sep_hour": [np.nan, np.nan, np.nan, np.nan],
            "y": [0.0, 0.0, 0.0, 0.0],
        }
    )
    p = np.array([0.6, 0.2, 0.1, 0.4])
    out = utility_report(matrix, p, tau=0.5)
    for key in ("net_benefit_at_threshold", "alerts_per_100_bed_days", "bed_days", "true_positives", "recall"):
        assert key in out
    assert out["bed_days"] == pytest.approx(len(matrix) / 24.0)
