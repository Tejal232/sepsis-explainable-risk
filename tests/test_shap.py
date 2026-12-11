"""SHAP/attribution output shape and ordering are contract-checked.

The API hands clinicians a ranked list of reasons, so two invariants must hold regardless of which
attribution backend produced the numbers: (1) the signed-effect matrix is ``(n_rows, n_features)``,
and (2) :func:`top_reasons` is ordered by decreasing absolute effect with every name drawn from the
supplied column list. The exactness of the fallback attribution is checked against a linear model
where the closed form is known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_risk.shap_explain import (
    Reason,
    attributions,
    direction_report,
    faithfulness_check,
    reason_text,
    signed_perturbation_attribution,
    top_reasons,
)


# ---------------------------------------------------------------------------
# top_reasons: ordering and shape contract
# ---------------------------------------------------------------------------


def test_top_reasons_is_ordered_by_decreasing_abs_effect():
    columns = ["lactate", "map_mmhg", "age", "temp", "spo2"]
    effects = np.array([3.0, -5.0, 1.0, -0.5, 2.0])
    values = np.array([4.0, 55.0, 70.0, 37.0, 95.0])
    reasons = top_reasons(values, effects, columns, k=3)
    assert [r.column for r in reasons] == ["map_mmhg", "lactate", "spo2"]
    mags = [abs(r.effect) for r in reasons]
    assert mags == sorted(mags, reverse=True)
    assert [r.direction for r in reasons] == ["lowers", "raises", "raises"]
    assert all(isinstance(r, Reason) and r.text for r in reasons)
    assert reasons[0].effect == pytest.approx(-5.0)
    assert reasons[0].value == pytest.approx(55.0)


def test_top_reasons_caps_at_the_number_of_features():
    columns = ["a", "b", "c"]
    reasons = top_reasons(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.3]), columns, k=9)
    assert len(reasons) == 3  # k larger than the feature count returns everything


# ---------------------------------------------------------------------------
# Attribution shapes
# ---------------------------------------------------------------------------


def test_signed_perturbation_matches_the_linear_closed_form():
    coef = np.array([2.0, -1.0, 0.5])
    x = np.array([[1.0, 1.0, 1.0], [0.0, 2.0, -1.0], [3.0, -2.0, 0.5]])
    baseline = np.zeros(3)
    out = signed_perturbation_attribution(lambda m: m @ coef, x, baseline, ["a", "b", "c"])
    assert out.shape == x.shape
    # With a baseline of zero, the drop effect of feature j is exactly coef_j * x_j.
    np.testing.assert_allclose(out, x * coef[None, :], atol=1e-9)


def test_attributions_matrix_is_rows_by_features():
    class LinearModel:
        def coef_(self):
            return np.array([1.0, -2.0, 0.5])

    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.0, 1.0, 2.0, 3.0], "c": [2.0, 2.0, 2.0, 2.0]})
    columns = ["a", "b", "c"]
    out = attributions(LinearModel(), frame, columns, method="coefficients")
    assert out.shape == (4, 3)
    x = frame.to_numpy("float64")
    np.testing.assert_allclose(out, (x - x.mean(axis=0)) * np.array([1.0, -2.0, 0.5]), atol=1e-9)


def test_attributions_shape_contract_holds_for_the_fallback_path():
    class Dummy:
        def predict(self, x):
            return x.sum(axis=1)

    frame = pd.DataFrame({"a": np.arange(6.0), "b": np.arange(6.0)[::-1]})
    out = attributions(Dummy(), frame, ["a", "b"], method="perturbation")
    assert out.shape == (6, 2)


# ---------------------------------------------------------------------------
# Direction report and narrative
# ---------------------------------------------------------------------------


def test_direction_report_flags_expected_direction_agreement():
    columns = ["lactate", "map_mmhg", "mystery_col"]
    values = np.array([[1.0, 0.0, 0.0], [2.0, -1.0, 0.0], [3.0, -2.0, 0.0]])  # lactate+, map-
    rep = direction_report(values, columns)
    assert {"column", "mean_effect", "expected_direction", "agrees"} <= set(rep.columns)
    by_col = rep.set_index("column")
    assert by_col.loc["lactate", "expected_direction"] == "positive"
    assert by_col.loc["lactate", "agrees"] == "True"
    assert by_col.loc["map_mmhg", "agrees"] == "True"
    assert by_col.loc["mystery_col", "expected_direction"] == "unspecified"
    assert by_col.loc["mystery_col", "agrees"] == ""


def test_reason_text_narrative_rules():
    assert "review the trend charts" in reason_text([])
    reasons = [
        Reason("lactate", "Lactate", "mmol/L", 4.0, 0.1, "raises", "Lactate 4.00 mmol/L raises risk"),
        Reason("map_mmhg", "MAP", "mmHg", 55.0, -0.2, "lowers", "MAP 55.00 mmHg lowers risk"),
    ]
    text = reason_text(reasons)
    assert text.endswith(".")
    assert "; ".join(r.text for r in reasons) + "." == text


def test_faithfulness_check_returns_its_contract_keys():
    x = np.random.default_rng(0).normal(0, 1, size=(20, 5))
    coef = np.array([3.0, -0.1, 2.0, 0.0, 0.0])
    values = x * coef[None, :]
    out = faithfulness_check(lambda m: m @ coef, x, values, k=2)
    assert set(out) == {"mean_abs_drop_top_k", "mean_abs_drop_random_k", "faithfulness_ratio"}
    assert np.isfinite(out["mean_abs_drop_top_k"])


# ---------------------------------------------------------------------------
# Torch-dependent path: skipped cleanly when torch is absent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unused", [None])
def test_integrated_gradients_output_shape(unused):
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def forward(self, x, static):
            return x.sum(dim=(1, 2))

    n, hours, channels = 5, 4, 3
    seq = np.random.default_rng(2).normal(size=(n, hours, channels)).astype("float32")
    statics = np.zeros((n, 0), dtype="float32")
    from sepsis_risk.shap_explain import integrated_gradients

    out = integrated_gradients(Tiny(), seq, statics, steps=8)
    assert out.shape == (n, channels)
