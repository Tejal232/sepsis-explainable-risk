"""FastAPI decision-support surface: status codes, schema, and the decision-support guardrails.

Every response must carry ``role = "decision_support"`` and a disclaimer, refuse implausible input
with 422, and never raise a confident alert when the input is degraded. The shared scoring path is
also exercised through the Lambda handler to keep the two entry points from drifting.
"""

from __future__ import annotations

import json

import pytest

from sepsis_risk.api import DISCLAIMER, ROLE, PredictResponse, lambda_handler

testlib = pytest.importorskip("fastapi.testclient")
TestClient = testlib.TestClient


@pytest.fixture(autouse=True)
def _redirect_alert_log(tmp_path, monkeypatch):
    """Keep audit writes out of the repository during the test run."""
    monkeypatch.setenv("SER_ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.setenv("SER_ALLOW_DEMO_MODEL", "1")


@pytest.fixture(scope="module")
def client():
    from sepsis_risk.api import app

    assert app is not None, "FastAPI app failed to build"
    return TestClient(app)


def _valid_payload():
    return {
        "stay_id": "T1",
        "age": 68.0,
        "sex": "M",
        "admission_category": "MEDICAL",
        "elixhauser_score": 4.0,
        "observations": [
            {"hour": 0, "heart_rate": 88, "map_mmhg": 76, "lactate": 1.5, "respiratory_rate": 18, "spo2": 97, "temperature_c": 36.9, "gcs": 15, "creatinine": 1.1, "platelets": 200, "bilirubin": 0.8, "wbc": 9, "inr": 1.1, "pf_ratio": 380, "urine_output_ml_hr": 120},
            {"hour": 1, "heart_rate": 101, "map_mmhg": 66, "lactate": 2.8, "respiratory_rate": 24, "spo2": 94, "temperature_c": 37.9, "gcs": 14, "creatinine": 1.5, "platelets": 150, "bilirubin": 1.1, "wbc": 14, "inr": 1.3, "pf_ratio": 300, "urine_output_ml_hr": 90},
            {"hour": 2, "heart_rate": 112, "map_mmhg": 60, "lactate": 3.6, "respiratory_rate": 28, "spo2": 92, "temperature_c": 38.4, "gcs": 13, "creatinine": 1.9, "platelets": 120, "bilirubin": 1.4, "wbc": 17, "inr": 1.5, "pf_ratio": 250, "urine_output_ml_hr": 60},
        ],
    }


# ---------------------------------------------------------------------------
# Read-only endpoints
# ---------------------------------------------------------------------------


def test_healthz_returns_model_metadata(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_version"], str)
    assert isinstance(body["threshold"], float)


def test_meta_declares_decision_support_role(client):
    r = client.get("/meta")
    assert r.status_code == 200
    body = r.json()
    assert body["role"] == ROLE == "decision_support"
    assert body["disclaimer"] == DISCLAIMER
    assert body["n_features"] > 0
    assert body["horizon_hours"] > 0


def test_report_endpoint_returns_json(client):
    r = client.get("/report")
    assert r.status_code == 200
    assert isinstance(r.json(), dict)


# ---------------------------------------------------------------------------
# Prediction contract
# ---------------------------------------------------------------------------


def test_predict_returns_schema_and_decision_support_framing(client):
    r = client.post("/predict", json=_valid_payload())
    assert r.status_code == 200
    body = r.json()
    PredictResponse(**body)  # validates the response schema
    assert body["role"] == "decision_support"
    assert body["disclaimer"] == DISCLAIMER
    assert 0.0 <= body["calibrated_risk"] <= 1.0
    assert body["risk_band"] in {"low", "moderate", "elevated", "high"}
    assert isinstance(body["alert"], bool)
    assert isinstance(body["audit_id"], str) and body["audit_id"]
    assert isinstance(body["top_reasons"], list)
    for reason in body["top_reasons"]:
        assert set(reason) >= {"column", "label", "value", "effect", "direction", "text"}
    assert body["model_version"]


def test_predict_rejects_paediatric_age_with_unprocessable_entity(client):
    payload = _valid_payload()
    payload["age"] = 10.0  # outside the adult plausibility range -> a refusal, not a score
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_negative_observation_hour(client):
    payload = _valid_payload()
    payload["observations"][0]["hour"] = -3
    assert client.post("/predict", json=payload).status_code == 422


def test_degraded_input_never_fires_an_alert(client):
    payload = _valid_payload()
    payload["observations"] = [{"hour": 0}]  # almost nothing to score on
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is True
    assert body["alert"] is False


def test_batch_endpoint_scores_each_request(client):
    r = client.post("/predict/batch", json=[_valid_payload(), _valid_payload()])
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and len(body) == 2
    assert body[0]["role"] == "decision_support"


# ---------------------------------------------------------------------------
# Lambda handler shares the same contract
# ---------------------------------------------------------------------------


def test_lambda_handler_health_route():
    res = lambda_handler({"httpMethod": "GET", "path": "/healthz"})
    assert res["statusCode"] == 200
    assert json.loads(res["body"])["status"] == "ok"


def test_lambda_handler_predict_route():
    res = lambda_handler({"httpMethod": "POST", "path": "/predict", "body": json.dumps(_valid_payload())})
    assert res["statusCode"] == 200
    body = json.loads(res["body"])
    assert body["role"] == "decision_support"


def test_lambda_handler_maps_invalid_payload_to_422():
    res = lambda_handler({"httpMethod": "POST", "path": "/predict", "body": json.dumps({"stay_id": "x", "age": 5, "sex": "M"})})
    assert res["statusCode"] == 422
    assert json.loads(res["body"])["role"] == "decision_support"
