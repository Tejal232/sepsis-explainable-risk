"""Leakage guards: the blacklist holds on the design matrix and splits are subject-disjoint.

``docs/architecture.md`` and ``docs/evaluation-plan.md`` cite this file as the assertion that no
onset/label/treatment-surrogate column reaches the model, and that every subject lives in exactly
one temporal split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_risk.cohort import temporal_split
from sepsis_risk.config import DEFAULT_PROTECTED_ATTRS, LEAKAGE_BLACKLIST, Settings
from sepsis_risk.features import build_feature_frame, design_columns, split_features

# ---------------------------------------------------------------------------
# design_columns: blacklist + protected-attribute stripping
# ---------------------------------------------------------------------------


def _hand_frame():
    return pd.DataFrame(
        {
            "stay_id": ["A", "B"],
            "subject_id": ["P1", "P2"],
            "hour": [0, 1],
            "y": [0, 1],
            "t_sep_hour": [5.0, np.nan],
            "race_category": ["White", "Black"],
            "age_band": ["under_65", "80_plus"],
            "first_icu_stay": [True, True],
            "heart_rate": [90.0, 120.0],
            "sofa_total": [2.0, 6.0],
        }
    )


def test_design_columns_drops_blacklist_and_evaluation_keys():
    cols = set(design_columns(_hand_frame()))
    assert not (cols & set(LEAKAGE_BLACKLIST))
    assert not (cols & set(DEFAULT_PROTECTED_ATTRS))
    assert {"stay_id", "subject_id", "hour", "y"} & cols == set()
    # The genuine physiologic features survive.
    assert {"heart_rate", "sofa_total"} <= cols


def test_design_columns_raises_when_an_unregistered_leaky_column_appears():
    """A blacklisted column that is neither an eval key nor a protected attr must trip the guard."""
    frame = _hand_frame()
    frame["days_to_sepsis"] = [3.0, 9.0]  # in LEAKAGE_BLACKLIST, not in EVAL_ONLY or protected
    with pytest.raises(ValueError, match="blacklist violated"):
        design_columns(frame)


# ---------------------------------------------------------------------------
# End-to-end on a real cohort built by the pipeline
# ---------------------------------------------------------------------------


def test_feature_frame_design_matrix_has_no_leaky_columns(cohort):
    result, _splits = cohort
    frame = build_feature_frame(result, Settings(synthetic_stays=result.stays.shape[0]))
    cols = set(design_columns(frame))
    assert not (cols & set(LEAKAGE_BLACKLIST))
    # Demographic keys used only for auditing are stripped; none reach the design matrix.
    assert not (cols & set(DEFAULT_PROTECTED_ATTRS))
    for never_a_feature in ("race_category", "age_band", "first_icu_stay", "sex"):
        assert never_a_feature not in cols


def test_split_features_design_matrices_are_disjoint_by_subject(cohort):
    result, splits = cohort
    settings = Settings()
    frame = build_feature_frame(result, settings)
    train, cal, test, _prep, spec = split_features(
        frame, splits.train_stays, splits.calibration_stays, splits.test_stays, settings
    )
    assert not (set(spec.columns) & set(LEAKAGE_BLACKLIST))
    for ds in (train, cal, test):
        assert not (set(ds.frame["stay_id"]) & set(LEAKAGE_BLACKLIST))
    # No stay (and therefore no subject) appears in more than one split.
    tr, ca, te = (set(d.frame["stay_id"]) for d in (train, cal, test))
    assert not (tr & ca) and not (tr & te) and not (ca & te)


# ---------------------------------------------------------------------------
# temporal_split discipline
# ---------------------------------------------------------------------------


def _stays_frame():
    rows = []
    # 12 subjects, two of them with two stays, ordered by intime.
    base = pd.Timestamp("2150-01-01")
    idx = 0
    for s in range(10):
        for _ in range(2 if s in (3, 7) else 1):
            rows.append({"stay_id": f"STAY{idx}", "subject_id": f"SUBJ{s}", "intime": base + pd.Timedelta(hours=5 * idx)})
            idx += 1
    return pd.DataFrame(rows)


def test_temporal_split_keeps_every_subject_in_one_split():
    stays = _stays_frame()
    splits = temporal_split(stays, 0.7, 0.1)
    groups = [set(splits.train_stays), set(splits.calibration_stays), set(splits.test_stays)]
    assert all(g for g in groups)
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])

    stay_to_subject = dict(zip(stays["stay_id"], stays["subject_id"], strict=False))
    subj_sets = [{stay_to_subject[s] for s in g} for g in groups]
    assert not (subj_sets[0] & subj_sets[1]) and not (subj_sets[0] & subj_sets[2]) and not (subj_sets[1] & subj_sets[2])
    # Both stays of a repeated subject land together.
    for s in (3, 7):
        owner = next(i for i, ss in enumerate(subj_sets) if f"SUBJ{s}" in ss)
        both = [st for st, sub in stay_to_subject.items() if sub == f"SUBJ{s}"]
        assert all(st in groups[owner] for st in both)


def test_temporal_split_rejects_infeasible_fractions():
    with pytest.raises(ValueError):
        temporal_split(_stays_frame(), 0.7, 0.4)
    with pytest.raises(ValueError):
        temporal_split(_stays_frame(), 0.0, 0.1)
