
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

HOLDOUT_PATH = ROOT / "data" / "holdout_features.csv"

# Fallback if your canonical file is stored under data/raw/
if not HOLDOUT_PATH.exists():
    HOLDOUT_PATH = ROOT / "data" / "raw" / "holdout_features.csv"

OUTPUT_DIR = ROOT / "predictions"
OUTPUT_PATH = OUTPUT_DIR / "holdout_predictions.csv"


# --------------------------------------------------
# 2. Feature columns used during V1 training
# --------------------------------------------------

FEATURE_COLUMNS = [
    "loom_age_yr",
    "thread_count",
    "power_cuts_min",
    "weaver_exp_yr",
    "humidity_pct",
    "shift_hours",
    "month",
    "day_of_week",
    "fabric",
    "shed",
]


# --------------------------------------------------
# 3. Prepare holdout features
# --------------------------------------------------

def prepare_holdout_features(df):
    df = df.copy()

    # Normalize fabric categories
    df["fabric"] = (
        df["fabric"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
    )

    fabric_mapping = {
        "cot": "cotton",
        "sil": "silk",
        "pol": "polyester",
    }

    df["fabric"] = df["fabric"].replace(fabric_mapping)

    # Normalize shed values
    df["shed"] = df["shed"].astype(str).str.strip()

    # Convert Shed 2 loom age from months to years
    shed_2_mask = df["shed"].str.lower() == "shed 2"
    df.loc[shed_2_mask, "loom_age_yr"] = (
        df.loc[shed_2_mask, "loom_age_yr"] / 12
    )

    # Replace sentinel value with missing value
    df["weaver_exp_yr"] = pd.to_numeric(
        df["weaver_exp_yr"], errors="coerce"
    )
    df.loc[df["weaver_exp_yr"] == -1, "weaver_exp_yr"] = np.nan

    # Date feature engineering
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_of_week

    # Select only the features used during training
    X = df[FEATURE_COLUMNS].copy()

    return X


# --------------------------------------------------
# 4. Main prediction workflow
# --------------------------------------------------

def main():

    print("Loading holdout dataset...")

    if not HOLDOUT_PATH.exists():
        raise FileNotFoundError(
            f"Holdout dataset not found: {HOLDOUT_PATH}"
        )

    holdout = pd.read_csv(HOLDOUT_PATH)

    print("Holdout shape:", holdout.shape)

    if "record_id" not in holdout.columns:
        raise ValueError("record_id column is missing")

    record_ids = holdout["record_id"].copy()

    print("\nPreparing holdout features...")
    X_holdout = prepare_holdout_features(holdout)

    print("Feature shape:", X_holdout.shape)

    # Connect to the root MLflow database
    mlflow.set_tracking_uri(
        f"sqlite:///{ROOT / 'mlflow.db'}"
    )

    # Load the model currently assigned the champion alias
    model_uri = "models:/MP212_Power_Loom_Model@champion"

    print("\nLoading champion model...")
    model = mlflow.sklearn.load_model(model_uri)

    print("Model loaded:", model_uri)

    # Generate predictions
    print("\nGenerating predictions...")
    predictions = model.predict(X_holdout)

    if len(predictions) != len(record_ids):
        raise ValueError("Prediction count does not match holdout rows")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain invalid numeric values")

    # Build the exact required output format
    result = pd.DataFrame({
        "record_id": record_ids,
        "prediction": predictions,
    })

    # Save output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\nPrediction generation completed!")
    print("Total predictions:", len(result))
    print("Output file:", OUTPUT_PATH)

    print("\nFirst five predictions:")
    print(result.head())

    print("\nOutput columns:", result.columns.tolist())


if __name__ == "__main__":
    main()
