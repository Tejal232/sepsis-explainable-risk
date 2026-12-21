"""Sepsis-onset label definition: lead-time window honored, no future information leaked.

The single most defensible property in the project: the patient-hour task must (a) drop every
row at or after the onset hour, and (b) mark a row positive only when onset falls strictly
inside ``(t, t + horizon]``. Both are asserted here directly on :func:`make_patient_hour_matrix`,
plus exactness of the SOFA components that feed onset detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_risk.labels import (
    LabelConfig,
    add_sofa_columns,
    build_sepsis3_labels,
    carry_forward,
    make_patient_hour_matrix,
    sepsis3_onset,
    sofa_cardiovascular,
    sofa_cns,
    sofa_coagulation,
    sofa_liver,
    sofa_renal,
    sofa_respiration,
    suspicion_of_infection,
)

# ---------------------------------------------------------------------------
# Lead-time window and the future-leak guard
# ---------------------------------------------------------------------------


def _labels(rows):
    return pd.DataFrame(rows, columns=["stay_id", "los_hours", "t_sep_hour"])


def test_no_scored_row_is_at_or_after_onset():
    """Rows from the onset hour onward must not exist: that is the future-information leak."""
    cfg = LabelConfig(horizon_hours=6, lead_buffer_hours=1)
    matrix = make_patient_hour_matrix(_labels([("S1", 12.0, 5.0)]), cfg)
    assert (matrix["hour"].to_numpy() < 5.0).all()
    # The onset hour itself (5) and everything after is excluded from scoring.
    assert 5 not in set(matrix["hour"].tolist())
    assert not matrix[matrix["hour"] >= 5.0].shape[0]


def test_positive_label_is_strictly_inside_the_lead_time_window():
    """y == 1 iff t < t_sep <= t + horizon; recompute independently and compare row by row."""
    horizon, onset, los = 2, 5.0, 10.0
    cfg = LabelConfig(horizon_hours=horizon, lead_buffer_hours=1)
    matrix = make_patient_hour_matrix(_labels([("S1", los, onset)]), cfg)
    expected = [(int(t < onset <= t + horizon)) for t in matrix["hour"]]
    assert matrix["y"].tolist() == expected
    # With horizon=2 only hours 3 and 4 are positive; the earlier in-window hours stay negative.
    assert matrix.loc[matrix["hour"].isin([3, 4]), "y"].tolist() == [1, 1]
    assert matrix.loc[matrix["hour"].isin([1, 2]), "y"].tolist() == [0, 0]


def test_lead_buffer_excludes_rows_close_to_admission_and_onset():
    """The at-risk window is [lead_buffer, min(t_sep, los) - lead_buffer); buffers are respected."""
    cfg = LabelConfig(horizon_hours=6, lead_buffer_hours=2)
    matrix = make_patient_hour_matrix(_labels([("S1", 12.0, 8.0)]), cfg)
    hours = matrix["hour"].tolist()
    assert min(hours) >= cfg.lead_buffer_hours
    assert max(hours) <= int(np.floor(8.0 - cfg.lead_buffer_hours))
    assert set(hours) == {2, 3, 4, 5, 6}


def test_non_septic_stay_is_all_negative_but_still_scored():
    cfg = LabelConfig(horizon_hours=6, lead_buffer_hours=1)
    matrix = make_patient_hour_matrix(_labels([("S0", 8.0, np.nan)]), cfg)
    assert matrix["y"].eq(1).sum() == 0
    assert matrix["hour"].tolist() == [1, 2, 3, 4, 5, 6, 7]


def test_long_negative_stay_is_capped_and_not_dominated():
    """A single long stay must not explode the matrix: only the configured window is emitted."""
    cfg = LabelConfig(horizon_hours=6, lead_buffer_hours=1, max_los_hours=720)
    matrix = make_patient_hour_matrix(_labels([("S0", 40.0, np.nan)]), cfg)
    assert matrix["hour"].max() == 39
    assert len(matrix) == 39


# ---------------------------------------------------------------------------
# SOFA component exactness (these thresholds decide the onset hour)
# ---------------------------------------------------------------------------


def test_sofa_respiration_requires_support_for_top_score():
    assert sofa_respiration(pd.Series([90.0]), respiratory_support=True).iloc[0] == 4
    assert sofa_respiration(pd.Series([90.0]), respiratory_support=False).iloc[0] == 3
    assert sofa_respiration(pd.Series([150.0])).iloc[0] == 2
    assert sofa_respiration(pd.Series([250.0])).iloc[0] == 1
    assert sofa_respiration(pd.Series([400.0])).iloc[0] == 0
    assert sofa_respiration(pd.Series([np.nan])).iloc[0] == 0


def test_sofa_coagulation_thresholds():
    got = sofa_coagulation(pd.Series([10, 40, 80, 120, 200, np.nan])).tolist()
    assert got == [4, 3, 2, 1, 0, 0]


def test_sofa_liver_thresholds_inclusive_at_boundaries():
    got = sofa_liver(pd.Series([13, 12, 2.5, 2.0, 1.5, 1.2, 0.8, 0.3])).tolist()
    assert got == [4, 4, 3, 3, 2, 2, 1, 0]


def test_sofa_cardiovascular_prefers_vasopressor_and_guards_missing_map():
    got = sofa_cardiovascular(pd.Series([80, 60, 80, 80, np.nan]), pd.Series([0.15, 0.0, 0.05, 0.0, 0.2])).tolist()
    assert got == [4, 2, 3, 0, 0]


def test_sofa_cns_thresholds():
    got = sofa_cns(pd.Series([5, 9, 12, 14, 15])).tolist()
    assert got == [4, 3, 2, 1, 0]


def test_sofa_renal_escalates_on_six_hour_oliguria():
    creat = pd.Series([0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    # Normal creatinine => 0, but a collapsing 6h urine sum must dominate upward.
    urine = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    got = sofa_renal(creat, urine, oliguria_threshold_ml=200.0, moderate_ml=500.0).tolist()
    assert got[-1] == 4
    # High creatinine alone also scores independently of urine output.
    assert sofa_renal(pd.Series([5.0])).iloc[0] == 4
    assert sofa_renal(pd.Series([2.0])).iloc[0] == 2


def test_add_sofa_columns_totals_all_six_components():
    hourly = pd.DataFrame(
        [{"pf_ratio": 90, "platelets": 40, "bilirubin": 2.5, "map_mmhg": 60, "gcs": 8, "creatinine": 2.0}]
    )
    out = add_sofa_columns(hourly)
    parts = [
        out["sofa_respiration"].iloc[0],
        out["sofa_coagulation"].iloc[0],
        out["sofa_liver"].iloc[0],
        out["sofa_cardiovascular"].iloc[0],
        out["sofa_cns"].iloc[0],
        out["sofa_renal"].iloc[0],
    ]
    assert out["sofa_total"].iloc[0] == pytest.approx(sum(parts))


# ---------------------------------------------------------------------------
# Suspicion window and the onset conjunction
# ---------------------------------------------------------------------------


def test_suspicion_of_infection_is_within_window_both_directions():
    hours = np.arange(0, 11)
    flags = suspicion_of_infection(hours, culture_hours=[5], antibiotic_hours=[], window_hours=2)
    assert [int(h) for h, f in zip(hours, flags, strict=False) if f] == [3, 4, 5, 6, 7]
    # No events at all => never suspected.
    assert not suspicion_of_infection(hours, [], [], 2).any()


def test_sepsis3_onset_needs_both_sofa_rise_and_suspicion():
    hours = np.arange(0, 8, dtype=float)
    sofa = np.array([0, 0, 3, 3, 3, 3, 3, 3], dtype=float)  # crosses baseline+2 at hour 2
    suspected = np.array([False, False, False, True, True, True, True, True])
    cfg = LabelConfig(sofa_delta=2, sofa_lookback_hours=24)
    # SOFA rose at hour 2 but suspicion only from hour 3 => onset is 3, not 2.
    assert sepsis3_onset(hours, sofa, suspected, baseline_sofa=0.0, cfg=cfg) == pytest.approx(3.0)
    # No suspicion => never meets the conjunction.
    assert sepsis3_onset(hours, sofa, np.zeros(8, bool), 0.0, cfg) is None


def test_carry_forward_caps_how_far_a_stale_lab_is_propagated():
    hourly = pd.DataFrame(
        {"stay_id": ["A"] * 5, "hour": [0, 1, 2, 3, 4], "lactate": [2.0, np.nan, np.nan, np.nan, np.nan]}
    )
    out = carry_forward(hourly, ["lactate"], limit=1)
    vals = out["lactate"].tolist()
    # Only one NaN may be filled by the carried value; beyond that the lab is considered stale.
    assert vals[0] == 2.0 and vals[1] == 2.0
    assert all(pd.isna(v) for v in vals[2:])


def test_build_sepsis3_labels_short_stays_are_excluded_and_onset_columns_present():
    stays = pd.DataFrame(
        [
            {"stay_id": "LONG", "subject_id": "P1", "los_hours": 20.0, "age": 65},
            {"stay_id": "SHORT", "subject_id": "P2", "los_hours": 2.0, "age": 70},
        ]
    )
    hours = np.arange(-10, 20, dtype=float)
    rising = (hours >= 6).astype(float) * 6  # SOFA jumps after hour 6 for LONG only
    hourly = pd.DataFrame({"stay_id": "LONG", "hour": hours, "creatinine": np.where(rising, 4.0, 0.8)})
    cultures = pd.DataFrame([{"stay_id": "LONG", "hour": 7.0}])
    antibiotics = pd.DataFrame([{"stay_id": "LONG", "hour": 7.0}])
    cfg = LabelConfig(min_los_hours=6)
    out = build_sepsis3_labels(stays, hourly, cultures, antibiotics, cfg)
    assert "SHORT" not in set(out["stay_id"])  # dropped by min_los_hours
    # The onset bookkeeping columns exist here but are on the leakage blacklist.
    assert {"t_sep_hour", "suspected_infection_hour", "sepsis"} <= set(out.columns)
    assert bool(out.loc[out["stay_id"] == "LONG", "sepsis"].iloc[0]) is True
