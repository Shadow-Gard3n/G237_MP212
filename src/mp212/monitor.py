import hashlib
from pathlib import Path

import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
import yaml

FEATURES = [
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
NUMERIC_COLS = [
    "loom_age_yr",
    "thread_count",
    "power_cuts_min",
    "weaver_exp_yr",
    "humidity_pct",
    "shift_hours",
]
TARGET = "metres_per_shift"
REPORTS_FINDINGS_PATH = Path("reports/findings.yaml")


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "month" not in df.columns or "day_of_week" not in df.columns:
        dt = pd.to_datetime(df["date"])
        df["month"] = dt.dt.month
        df["day_of_week"] = dt.dt.dayofweek
    return df


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    breakpoints = np.percentile(expected.dropna(), np.linspace(0, 100, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    breakpoints = np.unique(breakpoints)
    exp_counts = np.histogram(expected.dropna(), bins=breakpoints)[0] / len(expected.dropna())
    act_counts = np.histogram(actual.dropna(), bins=breakpoints)[0] / len(actual.dropna())
    exp_counts = np.clip(exp_counts, 1e-6, None)
    act_counts = np.clip(act_counts, 1e-6, None)
    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))


def main():
    train_df = add_date_features(pd.read_csv("data/processed/train_clean.csv"))
    later_df = add_date_features(pd.read_csv("data/raw/later.csv"))
    v1_model = joblib.load("models/model.joblib")

    # 1. PSI for all 6 numeric features
    psi_scores = {
        col: round(compute_psi(train_df[col], later_df[col]), 4) for col in NUMERIC_COLS
    }
    most_drifted = max(psi_scores, key=psi_scores.get)

    # 2. v1 MAE per shed on later.csv
    later_df["v1_pred"] = v1_model.predict(later_df[FEATURES])
    mae_by_group = {}
    for shed_val in ["Shed 1", "Shed 2", "Shed 3"]:
        sub = later_df[later_df["shed"] == shed_val]
        mae_by_group[shed_val] = round(
            float(mean_absolute_error(sub[TARGET], sub["v1_pred"])), 4
        )
    worst_group = max(mae_by_group, key=mae_by_group.get)

    # 3. Sort later.csv by date -> 70% train, 30% check
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(0.70 * len(later_sorted))
    later_70 = later_sorted.iloc[:split_idx]
    later_30 = later_sorted.iloc[split_idx:]

    retrain_df = pd.concat([train_df, later_70], ignore_index=True)

    # Clone & retrain v2 using the exact same pipeline architecture as v1
    v2_model = clone(v1_model)
    v2_model.fit(retrain_df[FEATURES], retrain_df[TARGET])

    mae_v1_check = round(
        float(mean_absolute_error(later_30[TARGET], v1_model.predict(later_30[FEATURES]))), 4
    )
    mae_v2_check = round(
        float(mean_absolute_error(later_30[TARGET], v2_model.predict(later_30[FEATURES]))), 4
    )
    decision = "promote" if mae_v2_check <= 0.92 * mae_v1_check else "keep"

    # 4. Log v2 to MLflow (Version 2) & promote if >= 8% improvement
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("MP212_Power_Loom_v1")
    data_sha256 = hashlib.sha256(open("data/raw/train.csv", "rb").read()).hexdigest()

    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_version", "v2")
        mlflow.log_metric("mae_v1_check", mae_v1_check)
        mlflow.log_metric("mae_later", mae_v2_check)
        mlflow.sklearn.log_model(
            v2_model,
            artifact_path="model",
            registered_model_name="MP212_Power_Loom_Model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    latest_ver = 1
    if decision == "promote":
        client = MlflowClient()
        versions = client.search_model_versions("name='MP212_Power_Loom_Model'")
        latest_ver = max(int(v.version) for v in versions)
        client.set_registered_model_alias(
            "MP212_Power_Loom_Model", "champion", str(latest_ver)
        )
        joblib.dump(v2_model, "models/model.joblib")
        print(f"Promoted version {latest_ver} to @champion and updated models/model.joblib!")

    # 5. Update ONLY reports/findings.yaml (not root findings.yaml)
    with REPORTS_FINDINGS_PATH.open("r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    if decision == "promote":
        findings["tracking"]["best_run_id"] = v2_run_id
        findings["tracking"]["champion_version"] = int(latest_ver)

    findings["monitoring"] = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": mae_v1_check,
        "mae_v2_on_check": mae_v2_check,
        "decision": decision,
    }

    with REPORTS_FINDINGS_PATH.open("w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print("Updated reports/findings.yaml successfully:")
    print(yaml.safe_dump(findings["monitoring"], sort_keys=False))


if __name__ == "__main__":
    main()