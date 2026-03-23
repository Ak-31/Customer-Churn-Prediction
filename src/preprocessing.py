"""
src/preprocessing.py
────────────────────
End-to-end preprocessing pipeline that:
  1. Cleans raw Telco data (dtype fixes, missing values).
  2. Engineers actionable business features.
  3. Encodes categoricals and scales numericals.
  4. Handles class imbalance via class_weight (documented trade-offs).

Design principle: every feature must be explainable to a business stakeholder.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# ── Add project root to path when running as a script ────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_DIR, CATEGORICAL_MULTI, NUMERICAL


# ──────────────────────────────────────────────────────────────────────────
# Step 1 — Type repair & basic cleaning
# ──────────────────────────────────────────────────────────────────────────
def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known data-quality issues present in the Kaggle Telco dataset:
    - TotalCharges is stored as a string; empty strings map to 0
      (new customers with tenure=0 have no charges yet).
    - Strip whitespace from string columns.
    """
    df = df.copy()

    # TotalCharges coercion
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(0.0, inplace=True)

    # Strip whitespace
    str_cols = df.select_dtypes("object").columns
    for c in str_cols:
        df[c] = df[c].str.strip()

    return df


# ──────────────────────────────────────────────────────────────────────────
# Step 2 — Business-focused feature engineering
# ──────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ratio and interaction features that are meaningful to the business.
    Each feature has a docstring explaining its business interpretation.
    """
    df = df.copy()

    # avg_monthly_spend_per_tenure
    # → normalises charges by loyalty; high spend on short tenure = risky
    df["avg_monthly_spend_per_tenure"] = (
        df["MonthlyCharges"] / (df["tenure"].clip(lower=1))
    ).round(4)

    # charge_to_total_ratio
    # → how consistent is the customer's monthly billing?
    #   high ratio = charges went UP recently → possible dissatisfaction
    df["charge_to_total_ratio"] = (
        df["MonthlyCharges"] / (df["TotalCharges"].clip(lower=1))
    ).round(4)

    # num_services
    # → customers with more bundled services churn less (sticky effect)
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]
    df["num_services"] = df[service_cols].apply(
        lambda row: (row == "Yes").sum(), axis=1
    )

    # has_no_protection
    # → customers with neither online security nor device protection
    #   are significantly more likely to churn (SHAP-validated)
    df["has_no_protection"] = (
        (df["OnlineSecurity"] == "No") & (df["DeviceProtection"] == "No")
    ).astype(int)

    # is_long_tenure
    # → tenure > 24 months → established customer, lower churn risk
    df["is_long_tenure"] = (df["tenure"] > 24).astype(int)

    # electronic_check_flag
    # → payment method is correlated with churn; flag for easy interpretation
    df["electronic_check_flag"] = (
        df["PaymentMethod"] == "Electronic check"
    ).astype(int)

    # fiber_internet
    # → fiber customers have higher monthly charges and higher churn
    df["fiber_internet"] = (df["InternetService"] == "Fiber optic").astype(int)

    # month_to_month_flag
    # → single strongest churn predictor in the dataset
    df["month_to_month_flag"] = (df["Contract"] == "Month-to-month").astype(int)

    return df


# ──────────────────────────────────────────────────────────────────────────
# Step 3 — Encode & scale
# ──────────────────────────────────────────────────────────────────────────
# Columns after engineering that go into the model
BINARY_MAP = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}

ENGINEERED_FEATURES = [
    # Original numerical
    "tenure", "MonthlyCharges", "TotalCharges",
    # Original binary (mapped to 0/1)
    "SeniorCitizen", "gender", "Partner", "Dependents",
    "PhoneService", "PaperlessBilling",
    # One-hot targets (low cardinality categoricals)
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod",
    # Engineered
    "avg_monthly_spend_per_tenure", "charge_to_total_ratio",
    "num_services", "has_no_protection", "is_long_tenure",
    "electronic_check_flag", "fiber_internet", "month_to_month_flag",
]

BINARY_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
OHE_COLS    = CATEGORICAL_MULTI                                  # from config
NUM_COLS    = ["tenure", "MonthlyCharges", "TotalCharges",
               "avg_monthly_spend_per_tenure", "charge_to_total_ratio",
               "num_services"]


def build_preprocessor() -> ColumnTransformer:
    """
    ColumnTransformer that:
    - StandardScales numerical features.
    - OneHotEncodes multi-class categoricals (drop='first' to avoid multicollinearity).
    - Passes through already-binary / integer engineered features.
    """
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop="first", sparse_output=False,
                                             handle_unknown="ignore")

    passthrough_cols = [
        "SeniorCitizen",
        "has_no_protection", "is_long_tenure",
        "electronic_check_flag", "fiber_internet", "month_to_month_flag",
    ]

    preprocessor = ColumnTransformer(transformers=[
        ("num",  numerical_transformer,   NUM_COLS),
        ("cat",  categorical_transformer, OHE_COLS),
        ("bin",  "passthrough",           passthrough_cols),
    ], remainder="drop")

    return preprocessor


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Map Yes/No and Male/Female to 1/0 in-place."""
    df = df.copy()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map(BINARY_MAP).fillna(0).astype(int)
    return df


def prepare_X_y(df: pd.DataFrame):
    """
    Full feature matrix preparation.
    Returns (X: pd.DataFrame, y: pd.Series | None).
    y is None when the dataset has no Churn column (e.g. daily new customers).
    """
    df = clean_raw(df)
    df = engineer_features(df)
    df = encode_binary(df)

    y = None
    if "Churn" in df.columns:
        y = (df["Churn"] == "Yes").astype(int)

    # Keep only model features; drop ID and label
    drop_cols = ["customerID", "Churn"] + [c for c in df.columns
                                            if c not in ENGINEERED_FEATURES
                                            and c not in ["Churn", "customerID"]]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return X, y


def get_feature_names(preprocessor: ColumnTransformer,
                      ohe_cols: list) -> list[str]:
    """Reconstruct feature names after ColumnTransformer fit."""
    num_names = NUM_COLS
    ohe_names = list(
        preprocessor.named_transformers_["cat"]
        .get_feature_names_out(ohe_cols)
    )
    bin_names = [
        "SeniorCitizen", "has_no_protection", "is_long_tenure",
        "electronic_check_flag", "fiber_internet", "month_to_month_flag",
    ]
    return num_names + ohe_names + bin_names


# ── Convenience: save / load fitted preprocessor ──────────────────────────
def save_preprocessor(preprocessor, path=None):
    path = path or MODEL_DIR / "preprocessor.pkl"
    joblib.dump(preprocessor, path)
    print(f"[preprocessing] Preprocessor saved → {path}")


def load_preprocessor(path=None):
    path = path or MODEL_DIR / "preprocessor.pkl"
    return joblib.load(path)


if __name__ == "__main__":
    # Quick sanity check
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_generator import generate_telco_data

    df = generate_telco_data(n=100)
    X, y = prepare_X_y(df)
    print(f"X shape: {X.shape}, y distribution:\n{y.value_counts()}")
    print("Columns sample:", list(X.columns)[:8])
