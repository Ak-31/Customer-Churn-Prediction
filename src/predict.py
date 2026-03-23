"""
src/predict.py
──────────────
Batch scoring module: loads the saved model and assigns each customer a
churn probability, risk segment, recommended action, and expected ROI.
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import prepare_X_y
from config import (MODEL_DIR, SCORED_TABLE, CLV, RETENTION_COST,
                    RETENTION_RATE, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD)


def load_model():
    model_path = MODEL_DIR / "best_model.pkl"
    thr_path   = MODEL_DIR / "best_threshold.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run train.py first.")
    return joblib.load(model_path), joblib.load(thr_path)


def _action(risk):
    mapping = {
        "High":   "Personal outreach call + 20% loyalty discount on annual contract upgrade",
        "Medium": "Targeted email: service tips + free Online Security trial (30 days)",
        "Low":    "Upsell / cross-sell: streaming bundle or device upgrade",
    }
    return mapping[risk]


def _expected_roi(risk, prob):
    if risk == "Low":
        return 0.0
    return round(CLV * RETENTION_RATE * prob - RETENTION_COST, 2)


def score_customers(df):
    model, threshold = load_model()
    X, y_true = prepare_X_y(df)
    probs = model.predict_proba(X)[:, 1]

    risk = pd.cut(
        probs,
        bins=[-0.001, MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD, 1.0],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    out = df[["customerID"]].copy() if "customerID" in df.columns else pd.DataFrame()
    out["churn_probability"]  = probs.round(4)
    out["predicted_churn"]    = (probs >= threshold).astype(int)
    out["risk_segment"]       = risk
    out["recommended_action"] = [_action(r) for r in risk]
    out["expected_roi"]       = [_expected_roi(r, p) for r, p in zip(risk, probs)]
    out["scored_at"]          = datetime.now().strftime("%Y-%m-%d %H:%M")

    if y_true is not None:
        out["actual_churn"] = y_true.values

    for col in ["Contract", "tenure", "MonthlyCharges", "InternetService"]:
        if col in df.columns:
            out[col] = df[col].values

    return out


def compute_roi(scored_df):
    high = scored_df[scored_df["risk_segment"] == "High"]
    med  = scored_df[scored_df["risk_segment"] == "Medium"]

    n_high       = len(high)
    n_medium     = len(med)
    n_targeted   = n_high + n_medium
    retained     = int(n_high * RETENTION_RATE)
    saved_rev    = retained * CLV
    campaign_cost= n_targeted * RETENTION_COST
    net_roi      = saved_rev - campaign_cost
    roi_pct      = (net_roi / max(campaign_cost, 1)) * 100

    result = {
        "n_total":       len(scored_df),
        "n_high_risk":   n_high,
        "n_medium_risk": n_medium,
        "n_low_risk":    len(scored_df) - n_high - n_medium,
        "n_targeted":    n_targeted,
        "est_retained":  retained,
        "saved_revenue": saved_rev,
        "campaign_cost": campaign_cost,
        "net_roi":       net_roi,
        "roi_pct":       round(roi_pct, 1),
        "assumptions":   {"CLV": CLV, "retention_cost": RETENTION_COST,
                          "retention_rate": RETENTION_RATE},
    }

    print("\n" + "="*55)
    print("  CAMPAIGN ROI PROJECTION")
    print("="*55)
    print(f"  Total customers scored     : {result['n_total']:,}")
    print(f"  High-risk (>70%)           : {n_high:,}")
    print(f"  Medium-risk (30-70%)       : {n_medium:,}")
    print(f"  Low-risk (<30%)            : {result['n_low_risk']:,}")
    print(f"  Customers targeted (H+M)   : {n_targeted:,}")
    print(f"  Expected retained @ {RETENTION_RATE:.0%}    : {retained:,}")
    print(f"  Saved revenue              : ${saved_rev:,.0f}")
    print(f"  Campaign cost              : ${campaign_cost:,.0f}")
    print(f"  Net ROI                    : ${net_roi:,.0f}  ({roi_pct:.0f}%)")
    print("="*55)
    return result


def update_risk_table(new_scores):
    if SCORED_TABLE.exists():
        existing = pd.read_csv(SCORED_TABLE)
        combined = pd.concat([existing, new_scores], ignore_index=True)
        combined = (combined.sort_values("scored_at")
                             .drop_duplicates(subset=["customerID"], keep="last"))
    else:
        combined = new_scores
    combined.to_csv(SCORED_TABLE, index=False)
    print(f"[predict] Risk table updated -> {SCORED_TABLE}  ({len(combined):,} rows)")
    return combined


if __name__ == "__main__":
    from config import HISTORICAL_DATA
    from src.data_generator import generate_telco_data

    if not HISTORICAL_DATA.exists():
        df = generate_telco_data()
        df.to_csv(HISTORICAL_DATA, index=False)
    else:
        df = pd.read_csv(HISTORICAL_DATA)

    scored = score_customers(df)
    roi    = compute_roi(scored)
    update_risk_table(scored)
    print("\nSample high-risk customers:")
    hr = scored[scored["risk_segment"] == "High"].head(5)
    print(hr[["customerID", "churn_probability", "risk_segment",
               "recommended_action"]].to_string(index=False))
