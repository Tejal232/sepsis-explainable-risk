"""Shared pytest fixtures and import bootstrap.

Inserts ``src`` on ``sys.path`` so ``import sepsis_risk`` works from a bare checkout
(``pytest``) without installing the package or exporting ``PYTHONPATH=src``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


@pytest.fixture(scope="session")
def settings():
    from sepsis_risk.config import Settings

    return Settings(dataset="synthetic", synthetic_stays=60, seed=7)


@pytest.fixture(scope="session")
def cohort(settings):
    """A small but real Sepsis-3 cohort built by the actual pipeline (session-scoped)."""
    from sepsis_risk.cohort import build_cohort, synthetic_stays, temporal_split

    raw = synthetic_stays(settings.synthetic_stays, seed=settings.seed, positive_rate=0.30)
    result = build_cohort(raw, settings)
    splits = temporal_split(result.stays, settings.train_fraction, settings.calibration_fraction)
    return result, splits


@pytest.fixture(scope="session")
def feature_frame(cohort):
    from sepsis_risk.features import build_feature_frame

    result, _ = cohort
    return build_feature_frame(result)


@pytest.fixture(scope="session")
def fitted_prep(feature_frame):
    from sepsis_risk.features import FeaturePrep, design_columns

    design = design_columns(feature_frame)
    return FeaturePrep().fit(feature_frame.loc[:, design])
