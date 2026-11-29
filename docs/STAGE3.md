# Stage 3 — Service, Container, CI, Kubernetes, Logging

**Owner:** Darsh Jasoria (S24CSEU0844), Batch 43 — Group G237, Problem MP212 (Power Loom Output, Kochi)

## What Stage 3 contains

| Part | Files |
|---|---|
| FastAPI service, request schema, JSON logging | `app/main.py` |
| Tests | `tests/test_api.py`, `tests/test_real_model.py`, `tests/conftest.py` |
| Container | `Dockerfile`, `.dockerignore` |
| CI | `.github/workflows/ci.yml` |
| Kubernetes | `k8s/deployment.yaml`, `k8s/service.yaml` |

## API

- `GET /health` returns `{"status": "ok", "model_loaded": true}`.
- `POST /predict` takes exactly 8 fields: `loom_age_yr`, `thread_count`, `power_cuts_min`,
  `weaver_exp_yr`, `humidity_pct`, `shift_hours`, `fabric`, `shed`.
- The client's two rules are in the pydantic schema, so a bad request gets **422** and never reaches the model:
  1. `power_cuts_min` > 250 is rejected (`le=250`).
  2. `loom_age_yr` < 0 is rejected (`ge=0`).
- Extra fields are refused, so the leaking column `metres_checked_at_folding` cannot be sent.
- The champion model also uses `month` and `day_of_week`. The request has no date, so the service
  derives both from the current date in India time (UTC+05:30).
- `loom_age_yr` is expected in **years** for every shed (the Shed 2 months mix-up exists only in `train.csv`).

Example:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "loom_age_yr": 10, "thread_count": 120, "power_cuts_min": 60, "weaver_exp_yr": 15,
  "humidity_pct": 60, "shift_hours": 9, "fabric": "cotton", "shed": "Shed 1"}'
```

## Logging

One JSON line per prediction, written to stdout only (never a file). It holds a request id, the loom/shift
inputs, the prediction and the latency. It holds no personal details.

## Run it

```bash
pip install -r requirements.txt pytest==8.3.4
pytest -q                                          # tests
uvicorn app.main:app --host 0.0.0.0 --port 8000    # run the API locally
docker build -t mp212-api:1.0 .                    # build the image
docker run -p 8000:8000 mp212-api:1.0              # run the container
kubectl apply -f k8s/                              # deploy: Deployment mp212-api (3 replicas), Service mp212-svc (80 -> 8000)
```

## Design choices (for the viva)

- Rules live in the schema, not in the endpoint, so invalid input never reaches the model.
- The Dockerfile copies `requirements.txt` and installs before copying the code, so the dependency layer is cached.
- Liveness waits longer (20 s) than readiness (5 s): a pod should become ready quickly, but should not be killed while still starting.
- The Service selector (`app: mp212-api`) matches the Pod labels.
- Tests build their own data and use a dummy model, so CI needs no CSV or DVC. One test also loads the real
  `models/model.joblib` to prove the committed champion works through the API.
- If Stage 4 promotes v2, replace `models/model.joblib`. The model must accept the same 10 columns
  (`MODEL_FEATURES` in `app/main.py`).
