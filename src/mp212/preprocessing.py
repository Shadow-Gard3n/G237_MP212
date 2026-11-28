
import pandas as pd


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


def clean_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw input features using the MP212 cleaning rules."""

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

    # Normalize shed names
    df["shed"] = df["shed"].astype(str).str.strip()

    # Convert Shed 2 loom age from months to years
    shed_2 = df["shed"].str.lower() == "shed 2"
    df.loc[shed_2, "loom_age_yr"] = (
        pd.to_numeric(df.loc[shed_2, "loom_age_yr"]) / 12
    )

    # Replace sentinel value
    df["weaver_exp_yr"] = pd.to_numeric(
        df["weaver_exp_yr"], errors="coerce"
    )
    df.loc[df["weaver_exp_yr"] == -1, "weaver_exp_yr"] = float("nan")

    return df


def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert cleaned input into the exact model feature format."""

    df = df.copy()

    # Date feature engineering
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_of_week

    # Select features in the same order used during training
    missing = set(FEATURE_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")

    return df[FEATURE_COLUMNS].copy()
