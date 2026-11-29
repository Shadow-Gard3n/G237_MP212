import math

import pytest
from fastapi.testclient import TestClient

from app.main import MODEL_PATH, app

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model file not present")

BASE = {
    "loom_age_yr": 10,
    "thread_count": 120,
    "power_cuts_min": 60,
    "weaver_exp_yr": 15,
    "humidity_pct": 60,
    "shift_hours": 9,
    "fabric": "cotton",
    "shed": "Shed 1",
}


def test_champion_model_predicts_for_every_shed_and_fabric():
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        for shed in ("Shed 1", "Shed 2", "Shed 3"):
            for fabric in ("cotton", "silk", "polyester"):
                response = client.post("/predict", json={**BASE, "shed": shed, "fabric": fabric})
                assert response.status_code == 200
                prediction = response.json()["prediction"]
                assert math.isfinite(prediction)
                assert 0 < prediction < 200
