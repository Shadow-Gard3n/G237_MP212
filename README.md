# MP212 – Power Loom Output Prediction (Kochi)
### SCSE3040 – MLOps Mini Project | Batch 43

An end-to-end MLOps pipeline for predicting the metres of cloth produced by a power loom during a shift for the Kochi Weavers' Cluster. The project covers data quality checks, preprocessing, experiment tracking, model registration, prediction serving, containerization, CI, Kubernetes deployment configuration, monitoring, retraining and final holdout prediction.

---

## Project Information

| Field | Details |
|---|---|
| Group ID | **G237** |
| Problem ID | **MP212 – Power Loom Output (Kochi)** |
| Course | SCSE3040 – MLOps |
| Batch | 43 |
| Faculty | Dr. Upasna Joshi |
| Prediction target | `metres_per_shift` |
| ML task | Regression |
| Evaluation metric | Mean Absolute Error (MAE) |

## Team Members

| Enrolment Number | Name | Responsibility |
|---|---|---|
| S24CSEU0844 | Darsh Jasoria | Service Lead |
| S24CSEU0701 | Aryan Gahlot | Model Lead |
| S24CSEU0745 | Harsh Chauhan | Data Lead |
| S24CSEU0691 | Ishita Tayal | Operations Lead |
| S24CSEU0791 | Gauranvi Mehra | Operations Lead |

---

## 1. Problem Overview

The Kochi Weavers' Cluster is a fictional power-loom organisation that receives cloth orders measured in metres. To plan production and provide realistic delivery estimates, the cluster needs to estimate how many metres of cloth each loom will produce during a shift.

The project builds a machine learning system that predicts **`metres_per_shift`**, the total cloth output in metres for a shift.

Since the target is a continuous numerical value, this is a **regression problem**. Model performance is evaluated using **Mean Absolute Error (MAE)**, which measures the average absolute difference between actual and predicted output. A lower MAE indicates better predictions.

## 2. Dataset Description

The project uses the datasets supplied for MP212:

| Dataset | Approximate rows | Purpose |
|---|---:|---|
| `train.csv` | 1,000 | January–June 2026 training data; contains data quality issues |
| `later.csv` | 300 | July–August 2026 data used for monitoring and retraining |
| `holdout_features.csv` | 250 | September 2026 records without target values; used for final predictions |

### Dataset Features

| Column | Description |
|---|---|
| `record_id` | Unique record identifier |
| `date` | Date of the production record |
| `loom_age_yr` | Age of the loom in years |
| `thread_count` | Number of threads per inch |
| `power_cuts_min` | Power-cut duration during the shift, in minutes |
| `weaver_exp_yr` | Weaver's experience in years |
| `humidity_pct` | Humidity level in the shed |
| `shift_hours` | Duration of the shift in hours |
| `fabric` | Fabric category |
| `shed` | Shed in which the loom operates |
| `metres_checked_at_folding` | Metres measured at the folding table |
| `metres_per_shift` | **Target: cloth produced during the shift, in metres** |

The original training data is version-controlled using DVC. The CSV files are not committed as ordinary Git-tracked files where DVC tracking is used.

## 3. Data Quality Audit and Preprocessing

The training dataset was examined for the seven data quality issues specified in the MP212 problem statement. The checks were implemented through project code rather than relying on manual inspection.

### Findings

| Data issue | Present? | Finding |
|---|---|---|
| Data leakage | Yes | `metres_checked_at_folding` must not be used as a prediction feature because it is measured after production |
| Unit mix-up | Yes | `loom_age_yr` is affected for `Shed 2`; the recorded value uses a factor of 12 |
| Sentinel value | Yes | `weaver_exp_yr` contains `-1` in 35 rows |
| Duplicate rows | No | No duplicate rows were identified |
| Stuck sensor | No | No stuck-sensor issue was identified |
| Target typos | No | No target values typed 10 times too large were identified |
| Spelling variants | Yes | The `fabric` column contains spelling variants; the number of true categories is 3 |

### Preprocessing

Data cleaning and preprocessing are implemented in:

`src/mp212/preprocessing.py`

The preprocessing workflow addresses the identified data quality issues and prepares the features for model training and prediction. The post-event measurement `metres_checked_at_folding` is excluded from the model inputs to prevent target leakage.

The data audit results are recorded in `reports/findings.yaml`.

## 4. Machine Learning and Experiment Tracking

The target variable is `metres_per_shift`. The project uses a scikit-learn regression pipeline and tracks experiments through **MLflow**.

### MLflow Configuration

| Component | Configuration |
|---|---|
| Tracking backend | SQLite |
| Database | `mlflow.db` |
| Experiment name | `MP212_Power_Loom_v1` |
| Registered model | `MP212_Power_Loom_Model` |
| Model alias | `champion` |
| Saved model | `models/model.joblib` |
| Best run ID | `87462aa7ac064e9aaccacce13a6861f5` |

The MLflow database records experiment runs, parameters and evaluation metrics. The selected model is registered in the MLflow Model Registry and identified through the `champion` alias.

### Experiment Results

Three model experiments were completed:

| Experiment | Status | Validation MAE |
|---|---|---:|
| GradientBoosting | FINISHED | **2.857116** |
| ExtraTrees_300 | FINISHED | 3.367070 |
| RandomForest_300 | FINISHED | 3.587857 |

**Best validation result:** GradientBoosting, with a validation MAE of **2.857116**.

The runs also record the `data_sha256` parameter to associate experiments with the original training dataset.

## 5. Model Monitoring and Data Drift

After the initial model (v1) was trained, `later.csv` was used to evaluate changes in the incoming data and model performance.

### 5.1 Population Stability Index (PSI)

PSI was calculated for every numeric feature using 10 bins to compare the cleaned training data with the later dataset.

| Numeric feature | PSI |
|---|---:|
| `loom_age_yr` | 0.0388 |
| `thread_count` | 0.0380 |
| `power_cuts_min` | **5.6581** |
| `weaver_exp_yr` | 0.0337 |
| `humidity_pct` | 0.0455 |
| `shift_hours` | 0.0299 |

**Most drifted feature:** `power_cuts_min`, with a PSI of **5.6581**.

### 5.2 MAE by Shed

The v1 model was evaluated separately for each shed using the later dataset.

| Shed | MAE |
|---|---:|
| Shed 1 | 7.3367 |
| Shed 2 | 7.8312 |
| Shed 3 | **10.2956** |

**Worst-served group:** Shed 3, with an MAE of **10.2956**.

This group-wise evaluation helps identify differences in prediction performance that could be hidden by a single overall metric.

## 6. Retraining and Model Promotion

The project follows the retraining procedure specified in the MP212 problem statement:

1. Sort `later.csv` by date.
2. Use the first 70% of the later dataset along with the cleaned training dataset to train v2.
3. Evaluate both v1 and v2 on the final 30% of the later dataset.
4. Apply the client's promotion condition before updating the champion model.

### Promotion Results

| Evaluation | MAE |
|---|---:|
| v1 on the final 30% check set | 8.560 |
| v2 on the final 30% check set | **4.511** |

The promotion rule requires v2 to achieve an MAE at least 8% lower than v1 on the check set.

The improvement is:

\[
\frac{8.560 - 4.511}{8.560}\times 100 \approx 47.30\%
\]

**Decision: Promote v2.**

Since v2 improves the check-set MAE by approximately 47.30%, it exceeds the required 8% improvement. The promoted model becomes the `champion` in the MLflow Model Registry.

## 7. Prediction API

The project uses **FastAPI** to expose the trained model through a REST API.

### Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Accepts loom and shift details and returns the predicted metres per shift |
| GET | `/health` | Health-check endpoint |

### Prediction Request Fields

The `POST /predict` request accepts exactly these fields:

- `loom_age_yr`
- `thread_count`
- `power_cuts_min`
- `weaver_exp_yr`
- `humidity_pct`
- `shift_hours`
- `fabric`
- `shed`

### Input Validation

The request schema uses Pydantic validation to enforce the client's constraints:

- `power_cuts_min` greater than 250 is rejected.
- `loom_age_yr` below 0 is rejected.

Invalid requests return HTTP **422 Unprocessable Entity** and are rejected before reaching the model.

The health endpoint returns:

```json
{
  "status": "ok"
}
```

The API implementation is located in `app/`.

## 8. Containerization

The application is packaged using Docker to provide a consistent runtime environment.

| Item | Configuration |
|---|---|
| Docker image | `mp212-api:1.0` |
| Application port | `8000` |
| Application server | Uvicorn |
| API framework | FastAPI |

The Docker image packages the API and its dependencies so that the service can run in a containerized environment.

## 9. Continuous Integration

GitHub Actions is used to automate testing whenever code is pushed to the repository.

Workflow file:

`.github/workflows/ci.yml`

The CI workflow installs the project dependencies and executes the pytest test suite. This helps identify errors early and verifies that the application tests continue to pass as the project changes.

## 10. Kubernetes Deployment

Kubernetes configuration files are provided to support deployment of the prediction API.

| Configuration | Value |
|---|---|
| Deployment name | `mp212-api` |
| Service name | `mp212-svc` |
| Replicas | 3 |
| Container port | 8000 |
| Service port | 80 |
| Readiness probe | `/health` |
| Liveness probe | `/health` |

The readiness and liveness probes use the health endpoint. The liveness probe is configured with a longer initial wait.

Configuration files:

- `k8s/deployment.yaml`
- `k8s/service.yaml`

These files describe the deployment and service configuration; a running Kubernetes cluster is not required just to inspect the configuration files.

## 11. Structured Logging

The FastAPI service writes structured JSON logs to standard output (stdout). Each prediction produces one JSON log line.

This provides a consistent format for observing API activity and makes logs easier to process in containerized environments. Customer personal details are not logged.

## 12. Final Holdout Predictions

The promoted `champion` model is used to generate predictions for all records in `data/holdout_features.csv`.

Output file:

`predictions/holdout_predictions.csv`

The output contains exactly two columns:

```csv
record_id,prediction
```

One prediction is generated for every holdout record. The file is prepared in the format required by the project marking tool.

## 13. Project Structure

```text
.
├── app/
│   └── main.py                  # FastAPI application
├── data/
│   └── raw/
│       ├── train.csv.dvc        # DVC-tracked training data
│       ├── later.csv.dvc        # DVC-tracked later data
│       └── holdout_features.csv # Holdout input features
├── docs/
│   └── STAGE3.md                # Stage 3 documentation
├── k8s/
│   ├── deployment.yaml          # Kubernetes Deployment
│   └── service.yaml             # Kubernetes Service
├── models/
│   └── model.joblib             # Champion model
├── predictions/
│   └── holdout_predictions.csv  # Final holdout predictions
├── reports/
│   └── findings.yaml            # Data and monitoring findings
├── src/
│   └── mp212/
│       └── preprocessing.py     # Data cleaning and preprocessing
├── tests/                       # Pytest test suite
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI workflow
├── Dockerfile
├── mlflow.db                    # MLflow tracking database
├── requirements.txt
└── README.md
```

## 14. Installation and Execution

### 1. Clone the repository

```bash
git clone <your-public-repository-url>
cd <your-repository-folder>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install pytest==8.3.4
```

### 3. Run the tests

```bash
pytest -q
```

### 4. Start the FastAPI application

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API is available at:

- API base URL: `http://localhost:8000`
- Interactive API documentation: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### 5. Build the Docker image

```bash
docker build -t mp212-api:1.0 .
```

### 6. Run the Docker container

```bash
docker run -p 8000:8000 mp212-api:1.0
```

### 7. Apply Kubernetes configurations

```bash
kubectl apply -f k8s/
```

> **Note:** The dataset files managed by DVC must be available in the expected project paths before running data-dependent training or monitoring steps. The commands above cover dependency installation, tests and service execution.

## 15. MLOps Concepts Demonstrated

This project brings together the major stages of an end-to-end MLOps workflow:

- **Data versioning:** DVC is used to track the original datasets.
- **Data validation and preprocessing:** The seven specified data quality issues are investigated and addressed.
- **Experiment tracking:** MLflow records model runs, parameters and evaluation metrics.
- **Model registry:** The selected model is registered and managed using the `champion` alias.
- **Model serving:** FastAPI exposes a prediction endpoint with request validation.
- **Containerization:** Docker packages the application and its dependencies.
- **Continuous integration:** GitHub Actions runs automated tests on pushes.
- **Orchestration configuration:** Kubernetes Deployment and Service files define the deployment.
- **Logging:** Predictions generate structured JSON logs.
- **Monitoring:** PSI and group-wise MAE are used to assess drift and model performance.
- **Retraining:** New data is incorporated into v2 and evaluated against the promotion rule.
- **Batch prediction:** The champion model generates predictions for the final holdout dataset.

---

## Conclusion

MP212 – Power Loom Output Prediction demonstrates a complete MLOps workflow for a production-oriented regression problem. Starting from data quality analysis and model experimentation, the project progresses through model registration, API development, Docker packaging, CI automation, Kubernetes configuration, monitoring and retraining.

The monitoring results identified `power_cuts_min` as the most drifted feature and Shed 3 as the worst-served group under v1. The retrained v2 model reduced the check-set MAE from 8.560 to 4.511, meeting the client's promotion requirement. The promoted champion model is then used for the final holdout predictions.
