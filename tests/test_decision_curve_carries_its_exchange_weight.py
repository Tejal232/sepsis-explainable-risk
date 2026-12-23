"""Decision-curve net benefit must carry the exchange weight its own docs specify.

`utility.net_benefit` returned `(TP - FP) / n`, i.e. the DCA formula with the
`tau / (1 - tau)` term replaced by 1. `docs/evaluation-plan.md` states that term,
the sibling column `net_benefit_treat_all` applies it, and `choose_threshold`
maximises the model column against it -- so the sweep compared two strategies on
two different scales and was numerically identical for every threshold in the grid.
"""

from __future__ import annotations

import numpy as np
import pytest

from sepsis_risk.utility import (
    choose_threshold,
    decision_curve,
    net_benefit,
    treat_all_net_benefit,
)

# 2 sepsis onsets among 10 patient-hours. Alerting at 0.1 catches both for 8 false
# alerts; alerting at 0.7 catches one for none.
Y = np.array([1.0, 1.0] + [0.0] * 8)
P = np.array([0.9, 0.4] + [0.5] * 4 + [0.1] * 4)


def test_net_benefit_applies_the_documented_exchange_weight():
    alert = np.array([True, True] + [True] * 8)  # TP=2, FP=8, n=10
    assert net_benefit(Y, alert, 0.5) == pytest.approx((2 - 8) / 10)
    assert net_benefit(Y, alert, 0.1) == pytest.approx((2 - 8 * (0.1 / 0.9)) / 10)
    assert net_benefit(Y, alert, 0.9) == pytest.approx((2 - 8 * 9.0) / 10)


def test_net_benefit_is_not_the_number_at_some_other_threshold():
    """The pre-fix body was a function of the confusion matrix only."""
    alert = P >= 0.1
    values = [net_benefit(Y, alert, tau) for tau in (0.05, 0.1, 0.2, 0.5)]
    assert len({round(v, 12) for v in values}) == len(values)


def test_an_alert_everyone_model_reproduces_the_treat_all_reference():
    """DCA self-consistency (Vickers & Elkin): 'screen everyone' IS treat-all."""
    alert_all = np.ones(len(Y), dtype=bool)
    for tau in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        assert net_benefit(Y, alert_all, tau) == pytest.approx(treat_all_net_benefit(Y, tau))


def test_decision_curve_columns_share_one_scale():
    """A constant-risk model must land on the treat-all column it is printed beside."""
    curve = decision_curve(Y, np.full(len(Y), 0.95), taus=[0.1, 0.3, 0.5])
    assert curve["net_benefit"].to_numpy() == pytest.approx(
        curve["net_benefit_treat_all"].to_numpy(), abs=1e-12
    )


def test_threshold_freeze_follows_the_model_being_shipped():
    """Pre-fix this froze tau=0.7, which alerts on one onset and misses the other.

    At tau=0.1 the unweighted score is -0.6, so the sweep read a strategy that
    catches both onsets as clinically worthless and preferred one that catches half.
    """
    choice = choose_threshold(Y, P, bed_days=len(Y) / 24.0, taus=[0.1, 0.3, 0.5, 0.7, 0.9],
                              max_alerts_per_100_bed_days=10_000)
    assert choice.maximised_subject_to_burden is True
    assert choice.tau == pytest.approx(0.1)
    assert choice.net_benefit == pytest.approx((2 - 8 * (0.1 / 0.9)) / 10)
    alerts = choice.tau <= P
    assert float(np.sum(alerts & (Y > 0.5)) / np.sum(Y > 0.5)) == pytest.approx(1.0)


def test_out_of_range_tau_has_no_net_benefit():
    """tau is a probability-like exchange rate, same contract as treat-all."""
    assert np.isnan(net_benefit(Y, P >= 0.5, 0.0))
    assert np.isnan(net_benefit(Y, P >= 0.5, 1.0))
