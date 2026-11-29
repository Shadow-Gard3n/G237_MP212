import json
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import IST, MODEL_FEATURES, app

VALID = {
    "loom_age_yr": 10,
    "thread_count": 120,
    "power_cuts_min": 60,
    "weaver_exp_yr": 15,
    "humidity_pct": 60,
    "shift_hours": 9,
    "fabric": "cotton",
    "shed": "Shed 1",
}


class DummyModel:
    def predict(self, X):
        self.seen = X
        return np.array([42.5] * len(X))


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "today_ist", lambda: datetime(2026, 11, 27, 10, 0, tzinfo=IST))
    app.state.model = DummyModel()
    yield TestClient(app)
    app.state.model = None


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid_and_date_features_added(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["prediction"] == 42.5
    seen = app.state.model.seen
    assert list(seen.columns) == MODEL_FEATURES
    assert int(seen.loc[0, "month"]) == 11
    assert int(seen.loc[0, "day_of_week"]) == 4


def test_rule_power_cuts_above_250_rejected(client):
    assert client.post("/predict", json={**VALID, "power_cuts_min": 251}).status_code == 422
    assert client.post("/predict", json={**VALID, "power_cuts_min": 250}).status_code == 200


def test_rule_negative_loom_age_rejected(client):
    assert client.post("/predict", json={**VALID, "loom_age_yr": -1}).status_code == 422
    assert client.post("/predict", json={**VALID, "loom_age_yr": 0}).status_code == 200


def test_missing_and_leaking_field_rejected(client):
    incomplete = dict(VALID)
    del incomplete["shed"]
    assert client.post("/predict", json=incomplete).status_code == 422
    leaking = {**VALID, "metres_checked_at_folding": 40.0}
    assert client.post("/predict", json=leaking).status_code == 422


def test_bad_category_rejected(client):
    assert client.post("/predict", json={**VALID, "shed": "Shed 9"}).status_code == 422
    assert client.post("/predict", json={**VALID, "fabric": "wool"}).status_code == 422


def test_fabric_spelling_is_normalised(client):
    assert client.post("/predict", json={**VALID, "fabric": " COTTON "}).status_code == 200


def test_503_when_model_missing():
    app.state.model = None
    assert TestClient(app).post("/predict", json=VALID).status_code == 503


def test_prediction_logged_as_json_line(client, capsys):
    client.post("/predict", json=VALID)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    record = json.loads(lines[-1])
    assert record["event"] == "prediction"
    assert record["prediction"] == 42.5
    assert "request_id" in record
