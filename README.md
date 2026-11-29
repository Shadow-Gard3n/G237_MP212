# MP212 Power Loom Output (Kochi): MLOps Mini Project

**Group:** G237  
**Problem:** MP212, Power Loom Output (Kochi)  
**Course:** SCSE3040 MLOps, Batch 43  
**Faculty:** Dr. Upasna Joshi

## Members

| Enrolment no. | Name |
|---|---|
| S24CSEU0691 | Ishita Tayal |
| S24CSEU0791 | Gauranvi Mehra |
| S24CSEU0844 | Darsh Jasoria |
| S24CSEU0701 | Aryan Gahlot |
| S24CSEU0745 | Harsh Chauhan |

## Problem

Kochi Weavers' Cluster takes cloth orders by the metre and needs to know how many metres each loom will weave in a shift. The target is `metres_per_shift`, a regression problem measured with MAE.

## Pipeline

| Stage | Contents |
|---|---|
| Data | `data/raw/*.csv.dvc` (DVC), audit of the seven data problems, cleaning in `src/mp212/preprocessing.py` |
| Tracking | MLflow in `mlflow.db`, experiment `MP212_Power_Loom_v1`, registered model `MP212_Power_Loom_Model` with alias `champion` |
| Model | `models/model.joblib`, a scikit-learn pipeline, loaded by the service |
| Service | FastAPI in `app/`: `POST /predict` and `GET /health` |
| Container | `Dockerfile`, image `mp212-api:1.0` |
| CI | `.github/workflows/ci.yml` runs pytest on every push |
| Kubernetes | `k8s/deployment.yaml` (3 replicas), `k8s/service.yaml` |
| Logging | one JSON line per prediction on stdout |

## Layout

```
app/            FastAPI service with request schema and JSON logging
src/mp212/      cleaning, training, holdout prediction
tests/          pytest tests
k8s/            Kubernetes files
models/         champion model
predictions/    holdout predictions
docs/           Stage 3 notes
```

## Run

```bash
pip install -r requirements.txt pytest==8.3.4
pytest -q
uvicorn app.main:app --host 0.0.0.0 --port 8000
docker build -t mp212-api:1.0 .
docker run -p 8000:8000 mp212-api:1.0
kubectl apply -f k8s/
```

## API

`POST /predict` takes `loom_age_yr`, `thread_count`, `power_cuts_min`, `weaver_exp_yr`, `humidity_pct`, `shift_hours`, `fabric` and `shed`. Requests with `power_cuts_min` above 250 or `loom_age_yr` below 0 are rejected with status 422.

`GET /health` returns `{"status": "ok"}`.

More detail is in [docs/STAGE3.md](docs/STAGE3.md).
