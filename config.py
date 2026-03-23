"""
config.py — Central configuration for the Churn Prediction Pipeline.
All tunable constants live here so nothing is hard-coded elsewhere.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
MODEL_DIR   = BASE_DIR / "models"
REPORT_DIR  = BASE_DIR / "reports"
DASH_DIR    = BASE_DIR / "dashboard"

for d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    d.mkdir(exist_ok=True)

# ── Data files ─────────────────────────────────────────────────────────────
HISTORICAL_DATA  = DATA_DIR / "telco_historical.csv"
DAILY_DATA       = DATA_DIR / "daily_new_customers.csv"
SCORED_TABLE     = DATA_DIR / "churn_risk_scores.csv"
PIPELINE_LOG     = DATA_DIR / "pipeline_run_log.csv"

# ── Business assumptions ───────────────────────────────────────────────────
CLV                  = 500      # Average Customer Lifetime Value ($)
RETENTION_COST       = 50       # Cost to contact + offer per customer ($)
RETENTION_RATE       = 0.20     # % of contacted high-risk churners retained

# ── Risk thresholds ────────────────────────────────────────────────────────
HIGH_RISK_THRESHOLD   = 0.70
MEDIUM_RISK_THRESHOLD = 0.30

# ── Model training ─────────────────────────────────────────────────────────
RANDOM_STATE   = 42
TEST_SIZE      = 0.20
VAL_SIZE       = 0.10          # of training set
TARGET_RECALL  = 0.70          # Business SLA: catch 70 % of churners
MIN_PRECISION  = 0.60          # while keeping precision ≥ 60 %

# ── Synthetic dataset ──────────────────────────────────────────────────────
N_HISTORICAL      = 7_043      # mirrors Kaggle Telco size
N_DAILY_NEW       = 50         # new customers per day in the pipeline
CHURN_RATE_BASE   = 0.265      # ~26.5 % baseline churn rate

# ── Feature groups (used in preprocessing) ────────────────────────────────
CATEGORICAL_BINARY = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn"
]
CATEGORICAL_MULTI = [
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
]
NUMERICAL = ["tenure", "MonthlyCharges", "TotalCharges"]

# ── Dashboard ──────────────────────────────────────────────────────────────
DASH_TITLE   = "Customer Churn Intelligence Dashboard"
BRAND_COLOR  = "#6C63FF"       # primary accent
