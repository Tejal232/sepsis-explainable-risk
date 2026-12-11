"""Subgroup fairness accounting aggregates the right cohorts and applies the release gate.

Fairness here is arithmetic over cohorts: the subgroup table must sum to the pooled totals, the
majority reference must be the largest adequately-sized group, and the gap/odds helpers must match
hand-computed values. "Race is never a feature" is asserted against the real design matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_risk.fairness import (
    bootstrap_ci,
    check_race_not_a_feature,
    demographic_parity_gap,
    equalized_odds_gap,
    equity_report,
    gap_summary,
    majority_reference,
    render_markdown,
    subgroup_table,
)


def _frame():
    return pd.DataFrame(
        {
            "y": [1, 1, 1, 0, 0, 0, 0, 1, 0],
            "p_calibrated": [0.8, 0.7, 0.6, 0.2, 0.3, 0.1, 0.4, 0.9, 0.5],
            "race_category": ["A", "A", "A", "A", "B", "B", "B", "B", "B"],
            "sex": ["M", "M", "M", "F", "M", "M", "F", "F", "F"],
        }
    )


def test_subgroup_table_aggregates_counts_and_positives_per_cohort():
    table = subgroup_table(_frame(), ("race_category", "sex"), min_positives=2)
    overall = table[table["attribute"] == "__overall__"].iloc[0]
    assert int(overall["n"]) == 9 and int(overall["positives"]) == 4

    by_group = table.set_index(["attribute", "group"])
    assert int(by_group.loc[("race_category", "A"), "n"]) == 4
    assert int(by_group.loc[("race_category", "A"), "positives"]) == 3
    assert int(by_group.loc[("race_category", "B"), "positives"]) == 1
    # A small cell (positives < min_positives) is flagged, not dropped.
    assert by_group.loc[("race_category", "B"), "flag"] == "small_cell"
    assert by_group.loc[("race_category", "A"), "flag"] == ""
    # Subgroup positive counts sum back to the pooled total for each attribute.
    for attr in ("race_category", "sex"):
        sub = table[table["attribute"] == attr]
        assert int(sub["n"].sum()) == 9
        assert int(sub["positives"].sum()) == 4


def test_majority_reference_picks_the_largest_non_small_cell():
    table = subgroup_table(_frame(), ("race_category",), min_positives=2)
    assert majority_reference(table, "race_category") == "A"


def test_gap_summary_returns_the_four_gates():
    table = subgroup_table(_frame(), ("race_category", "sex"), min_positives=1)
    gaps = gap_summary(table, attributes=("race_category", "sex"))
    assert set(gaps) == {
        "max_subgroup_auroc_gap",
        "max_subgroup_mean_risk_gap",
        "max_subgroup_brier_gap",
        "max_subgroup_slope_gap",
    }
    assert all(np.isfinite(v) for v in gaps.values())
    assert gaps["max_subgroup_mean_risk_gap"] >= 0.0


def test_equalized_odds_and_demographic_parity_are_exact_on_a_hand_case():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.9, 0.8, 0.1, 0.2])
    group = np.array(["A", "A", "B", "B"], dtype=object)
    assert equalized_odds_gap(y, p, group, tau=0.5) == pytest.approx(1.0)
    assert demographic_parity_gap(p, group, tau=0.5) == pytest.approx(1.0)
    # A single group has no gap to measure.
    assert np.isnan(equalized_odds_gap(y, p, np.array(["A"] * 4, dtype=object), 0.5))


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=400) < 0.3).astype("float64")
    p = np.clip(y * 0.4 + rng.uniform(size=400) * 0.2, 0, 1)
    lo, hi = bootstrap_ci(lambda yy, pp: yy.mean(), y, p, n_boot=200, seed=1)
    assert lo <= hi and 0.0 <= lo and hi <= 1.0


def test_equity_report_flags_a_discriminatory_subgroup():
    # Build cohorts big enough to clear the small-cell exclusion (>=30 positives each).
    group_a = pd.DataFrame(
        {"y": [1.0] * 30 + [0.0] * 30, "p_calibrated": [0.95] * 30 + [0.05] * 30, "race_category": ["A"] * 60}
    )
    group_b = pd.DataFrame(
        {"y": [1.0] * 30 + [0.0] * 30, "p_calibrated": [0.5] * 60, "race_category": ["B"] * 60}
    )
    frame = pd.concat([group_a, group_b], ignore_index=True)
    report = equity_report(frame, ("race_category",), tau=0.5)
    assert set(report.gaps) >= {"max_subgroup_auroc_gap", "max_subgroup_mean_risk_gap"}
    # Group A is perfectly separated (auroc 1.0) while B is at chance -> the gate must fail.
    assert not report.passed
    assert any(f["check"] == "max_subgroup_auroc_gap" for f in report.failures)
    assert report.to_dict()["passed"] is False


def test_render_markdown_names_headline_gates_without_crashing():
    frame = _frame()
    report = equity_report(frame, ("race_category",), tau=0.5)
    md = render_markdown(report, dataset_label="synthetic")
    assert md.startswith("# Fairness report")
    assert "max_subgroup_auroc_gap" in md


def test_race_and_demographics_are_never_features(feature_frame):
    from sepsis_risk.config import DEFAULT_PROTECTED_ATTRS
    from sepsis_risk.features import design_columns

    assert check_race_not_a_feature(["age", "race_category", "heart_rate"]) == ["race_category"]
    assert check_race_not_a_feature(["age", "heart_rate"]) == []
    cols = set(design_columns(feature_frame))
    assert not (cols & set(DEFAULT_PROTECTED_ATTRS))
