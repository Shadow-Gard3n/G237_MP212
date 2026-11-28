
from pathlib import Path
import hashlib

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from mlflow.tracking import MlflowClient

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

CLEAN_DATA_PATH = ROOT / "data" / "processed" / "train_clean.csv"
ORIGINAL_DATA_PATH = ROOT / "data" / "raw" / "train.csv"
PARAMS_PATH = ROOT / "params.yaml"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Read configuration
with open(PARAMS_PATH, "r") as file:
    params = yaml.safe_load(file) or {}

RANDOM_STATE = params.get("random_state", 42)
TEST_SIZE = params.get("test_size", 0.2)

# MLflow configuration
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")

mlflow.set_experiment("MP212_Power_Loom_v1")


# ==================================================
# 2. LOAD CLEANED DATA
# ==================================================

print("\nLoading cleaned dataset...")

df = pd.read_csv(CLEAN_DATA_PATH)

TARGET = "metres_per_shift"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

# Remove target and columns that must not be features
columns_to_drop = [
    "record_id",
    "metres_checked_at_folding",
]

X = df.drop(
    columns=[
        TARGET,
        *[col for col in columns_to_drop if col in df.columns]
    ]
)

y = df[TARGET]

# Convert date into useful numerical features
X["date"] = pd.to_datetime(X["date"], errors="coerce")

X["month"] = X["date"].dt.month
X["day_of_week"] = X["date"].dt.dayofweek

X = X.drop(columns=["date"])

print("Dataset shape:", df.shape)
print("Feature shape:", X.shape)
print("Target shape:", y.shape)


# ==================================================
# 3. IDENTIFY FEATURE TYPES
# ==================================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# ==================================================
# 4. TRAIN-VALIDATION SPLIT
# ==================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))


# ==================================================
# 5. PREPROCESSING PIPELINE
# ==================================================

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numeric_features
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ==================================================
# 6. DEFINE MODEL CONFIGURATIONS
# ==================================================

experiments = {
    "RandomForest_300": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "ExtraTrees_300": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )
}


# ==================================================
# 7. COMPUTE ORIGINAL DATA SHA-256
# ==================================================

print("\nCalculating original dataset SHA-256...")

data_sha256 = hashlib.sha256(
    ORIGINAL_DATA_PATH.read_bytes()
).hexdigest()

print("SHA-256:", data_sha256)


# ==================================================
# 8. RUN EXPERIMENTS WITH MLFLOW
# ==================================================

results = []

print("\nStarting model experiments...")

for model_name, regressor in experiments.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

    with mlflow.start_run(run_name=model_name) as run:

        # Train model
        pipeline.fit(X_train, y_train)

        # Predict validation data
        predictions = pipeline.predict(X_val)

        # Calculate MAE
        mae = mean_absolute_error(
            y_val,
            predictions
        )

        # Log parameters
        mlflow.log_params({
            "model_name": model_name,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE
        })

        # Log original dataset hash
        mlflow.log_param(
            "data_sha256",
            data_sha256
        )

        # Log evaluation metric
        mlflow.log_metric(
            "mae_validation",
            mae
        )

        # Save model in MLflow using cloudpickle
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format="cloudpickle"
        )

        # Store experiment result
        results.append({
            "model_name": model_name,
            "mae": mae,
            "run_id": run.info.run_id
        })

        print(f"{model_name} MAE: {mae:.4f}")
        print(f"Run ID: {run.info.run_id}")


# ==================================================
# 9. COMPARE EXPERIMENTS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="mae",
    ascending=True
)

print("\n====================================")
print("MODEL COMPARISON")
print("====================================")

print(results_df.to_string(index=False))

best_result = results_df.iloc[0]

best_model_name = best_result["model_name"]
best_mae = best_result["mae"]
best_run_id = best_result["run_id"]

print("\nBest model:", best_model_name)
print("Best validation MAE:", best_mae)


# ==================================================
# 10. REGISTER BEST MODEL IN MLFLOW
# ==================================================

print("\nRegistering best model...")

REGISTERED_MODEL_NAME = "MP212_Power_Loom_Model"

model_uri = f"runs:/{best_run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=REGISTERED_MODEL_NAME
)

client = MlflowClient()

# Assign champion alias
client.set_registered_model_alias(
    name=REGISTERED_MODEL_NAME,
    alias="champion",
    version=registered_model.version
)

print("Registered model:", REGISTERED_MODEL_NAME)
print("Version:", registered_model.version)
print("Champion alias assigned.")


# ==================================================
# 11. SAVE BEST MODEL LOCALLY
# ==================================================

print("\nSaving best model locally...")

best_model = mlflow.sklearn.load_model(
    model_uri
)

joblib.dump(
    best_model,
    MODEL_DIR / "model.joblib"
)

print("Saved:", MODEL_DIR / "model.joblib")


# ==================================================
# 12. FINAL SUMMARY
# ==================================================

print("\n====================================")
print("STAGE 2 - V1 TRAINING COMPLETED")
print("====================================")

print("Total experiments:", len(results_df))
print("Best model:", best_model_name)
print("Best MAE:", round(best_mae, 4))
print("Registered version:", registered_model.version)
print("Alias: champion")
print("Model path:", MODEL_DIR / "model.joblib")

print("\nAll experiments completed successfully!")
