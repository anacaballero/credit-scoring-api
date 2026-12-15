import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID = {
    "job": 2,
    "housing": "own",
    "saving_accounts": "little",
    "checking_account": "moderate",
    "credit_amount": 5951,
    "duration": 48,
    "purpose": "radio/TV",
    "age": 22,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_version"]


def test_predict_returns_probability_and_decision():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["decision"] in {"approve", "review"}
    expected = "review" if body["default_probability"] >= body["threshold"] else "approve"
    assert body["decision"] == expected


def test_unknown_category_is_rejected():
    response = client.post("/predict", json={**VALID, "housing": "castle"})
    assert response.status_code == 422


def test_missing_field_is_rejected():
    incomplete = {key: value for key, value in VALID.items() if key != "age"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_sex_is_not_an_input():
    response = client.post("/predict", json={**VALID, "sex": "female"})
    assert response.status_code == 200
    assert response.json() == client.post("/predict", json=VALID).json()


def test_prediction_is_logged(prediction_log):
    body = client.post("/predict", json=VALID).json()
    lines = prediction_log.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["credit_amount"] == VALID["credit_amount"]
    assert record["default_probability"] == body["default_probability"]
    assert record["model_version"] == body["model_version"]


def test_rejected_request_is_not_logged(prediction_log):
    client.post("/predict", json={**VALID, "housing": "castle"})
    assert not prediction_log.exists()
