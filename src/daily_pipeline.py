"""
src/daily_pipeline.py
──────────────────────
Simulates a production MLOps batch-scoring pipeline.

What it does each run
─────────────────────
  1. Simulate ingestion of N new customers (or load a real CSV).
  2. Apply the same preprocessing as training (no data leakage).
  3. Score all new customers with the saved best model.
  4. Upsert scores into the persistent churn risk table.
  5. Log the run metadata (timestamp, rows processed, risk distribution).
  6. Print a summary for monitoring.

Run modes
─────────
  python -m src.daily_pipeline              # simulate one day
  python -m src.daily_pipeline --days 30    # simulate 30 days of ingestion
  python -m src.daily_pipeline --file path  # score an external CSV

MLOps notes
───────────
  In production this script would be triggered by:
    - Airflow / Prefect DAG (daily at 02:00)
    - Cloud scheduler (AWS EventBridge, GCP Cloud Scheduler)
  The model is loaded fresh each run so hot-swaps happen automatically
  when a new best_model.pkl is deployed.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (DATA_DIR, PIPELINE_LOG, N_DAILY_NEW)
from src.data_generator import generate_daily_batch
from src.predict import score_customers, compute_roi, update_risk_table


# ── Single pipeline run ───────────────────────────────────────────────────
def run_daily_pipeline(date_str: str = None,
                       n_new: int = N_DAILY_NEW,
                       input_file: str = None) -> dict:
    """
    Execute one day's batch scoring.

    Parameters
    ----------
    date_str   : ISO date string (YYYY-MM-DD); defaults to today
    n_new      : number of new customers to simulate
    input_file : optional path to external CSV (overrides simulation)
    """
    run_start = time.time()
    date_str  = date_str or datetime.now().strftime("%Y-%m-%d")
    print(f"\n{'='*60}")
    print(f"  DAILY CHURN PIPELINE  |  {date_str}")
    print(f"{'='*60}")

    # ── 1. Ingest ─────────────────────────────────────────────────────────
    if input_file:
        df_new = pd.read_csv(input_file)
        print(f"[pipeline] Loaded {len(df_new):,} rows from {input_file}")
    else:
        # Use a deterministic seed per date so reruns are reproducible
        seed_offset = sum(ord(c) for c in date_str) % 100_000
        df_new = generate_daily_batch(n=n_new, offset_id=seed_offset)
        print(f"[pipeline] Simulated {len(df_new):,} new customer records")

    # ── 2. Score ──────────────────────────────────────────────────────────
    scored = score_customers(df_new)

    # ── 3. ROI projection ─────────────────────────────────────────────────
    roi = compute_roi(scored)

    # ── 4. Upsert risk table ──────────────────────────────────────────────
    full_table = update_risk_table(scored)

    # ── 5. Log run ────────────────────────────────────────────────────────
    elapsed = round(time.time() - run_start, 2)
    log_row = {
        "run_date":        date_str,
        "rows_processed":  len(scored),
        "n_high_risk":     roi["n_high_risk"],
        "n_medium_risk":   roi["n_medium_risk"],
        "n_low_risk":      roi["n_low_risk"],
        "est_retained":    roi["est_retained"],
        "net_roi":         roi["net_roi"],
        "elapsed_sec":     elapsed,
        "run_timestamp":   datetime.now().isoformat(),
    }

    if PIPELINE_LOG.exists():
        log_df = pd.read_csv(PIPELINE_LOG)
        # Overwrite if same date (idempotent)
        log_df = log_df[log_df["run_date"] != date_str]
        log_df = pd.concat([log_df, pd.DataFrame([log_row])], ignore_index=True)
    else:
        log_df = pd.DataFrame([log_row])

    log_df.to_csv(PIPELINE_LOG, index=False)

    print(f"\n[pipeline] Run complete in {elapsed}s")
    print(f"[pipeline] Log updated  -> {PIPELINE_LOG}")
    return log_row


# ── Multi-day simulation ───────────────────────────────────────────────────
def simulate_days(n_days: int = 7):
    """Simulate `n_days` of daily pipeline runs."""
    base_date = datetime.today()
    results   = []
    for i in range(n_days):
        day = (base_date - timedelta(days=n_days - 1 - i)).strftime("%Y-%m-%d")
        row = run_daily_pipeline(date_str=day)
        results.append(row)

    print("\n" + "="*60)
    print(f"  MULTI-DAY SIMULATION SUMMARY ({n_days} days)")
    print("="*60)
    df_log = pd.DataFrame(results)
    print(df_log[["run_date", "rows_processed", "n_high_risk",
                   "net_roi", "elapsed_sec"]].to_string(index=False))

    avg_roi = df_log["net_roi"].mean()
    total   = df_log["net_roi"].sum()
    print(f"\n  Avg daily net ROI : ${avg_roi:,.0f}")
    print(f"  Total over period : ${total:,.0f}")
    return df_log


# ── Model drift monitor (lightweight) ────────────────────────────────────
def check_model_drift():
    """
    Simple population stability check.
    Compares risk distribution in the latest daily batch against the
    historical baseline.  Flags if high-risk % deviates > 10 pp.
    In production this would trigger a retraining alert.
    """
    from config import SCORED_TABLE, HISTORICAL_DATA

    if not SCORED_TABLE.exists():
        print("[drift] No scored table found.")
        return

    scored = pd.read_csv(SCORED_TABLE)
    # Latest day
    latest_date  = scored["scored_at"].max()[:10]
    latest_batch = scored[scored["scored_at"].str.startswith(latest_date)]
    hist_high_pct = 0.265   # baseline from training (approx churn rate)

    if len(latest_batch) == 0:
        return

    curr_high_pct = (latest_batch["risk_segment"] == "High").mean()
    drift = abs(curr_high_pct - hist_high_pct)

    status = "OK" if drift < 0.10 else "ALERT"
    print(f"\n[drift] {status} — High-risk rate: {curr_high_pct:.1%}  "
          f"(baseline: {hist_high_pct:.1%}  |  drift: {drift:.1%})")
    if status == "ALERT":
        print("[drift] Consider triggering model retraining.")


# ── CLI ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily Churn Pipeline")
    parser.add_argument("--days",   type=int, default=1,
                        help="Number of days to simulate (default: 1)")
    parser.add_argument("--file",   type=str, default=None,
                        help="Path to external CSV to score")
    parser.add_argument("--drift",  action="store_true",
                        help="Run drift check after scoring")
    args = parser.parse_args()

    if args.days > 1:
        simulate_days(n_days=args.days)
    else:
        run_daily_pipeline(input_file=args.file)

    if args.drift:
        check_model_drift()
