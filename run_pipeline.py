"""
run_pipeline.py
───────────────
Master orchestrator for the Churn Prediction project.

Runs the complete pipeline in sequence:
  1. Data generation (if no data file present)
  2. EDA with visualisations
  3. Model training (LogReg + RF + GradientBoosting)
  4. Model interpretability (feature importances + business narrative)
  5. Batch scoring of all historical customers
  6. ROI projection
  7. 7-day pipeline simulation (MLOps demo)

Usage
─────
  python run_pipeline.py              # full run
  python run_pipeline.py --skip-eda   # skip EDA charts
  python run_pipeline.py --skip-train # use cached model
  python run_pipeline.py --days 30    # simulate 30 pipeline days
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import HISTORICAL_DATA, MODEL_DIR


def main():
    parser = argparse.ArgumentParser(description="Churn Prediction Pipeline")
    parser.add_argument("--skip-eda",   action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--days",       type=int, default=7,
                        help="Days of pipeline simulation (default: 7)")
    args = parser.parse_args()

    t0 = time.time()
    print("\n" + "█"*60)
    print("  CHURN PREDICTION PIPELINE — FULL RUN")
    print("█"*60)

    # ── 1. Data ──────────────────────────────────────────────────────────
    print("\n[STEP 1/6] Data Preparation")
    import pandas as pd
    from src.data_generator import generate_telco_data

    if not HISTORICAL_DATA.exists():
        print("  Generating synthetic Telco dataset...")
        df = generate_telco_data()
        df.to_csv(HISTORICAL_DATA, index=False)
        print(f"  Saved {len(df):,} records → {HISTORICAL_DATA}")
    else:
        df = pd.read_csv(HISTORICAL_DATA)
        print(f"  Loaded {len(df):,} records from {HISTORICAL_DATA}")

    churn_rate = (df["Churn"] == "Yes").mean()
    print(f"  Churn rate: {churn_rate:.1%}  |  Shape: {df.shape}")

    # ── 2. EDA ────────────────────────────────────────────────────────────
    if not args.skip_eda:
        print("\n[STEP 2/6] Exploratory Data Analysis")
        from src.eda import run_eda
        run_eda(df)
    else:
        print("\n[STEP 2/6] EDA — SKIPPED")

    # ── 3. Training ───────────────────────────────────────────────────────
    if not args.skip_train:
        print("\n[STEP 3/6] Model Training")
        from src.train import train_all_models
        results = train_all_models(df)
    else:
        if not (MODEL_DIR / "best_model.pkl").exists():
            print("  No cached model found — running training anyway...")
            from src.train import train_all_models
            results = train_all_models(df)
        else:
            print("\n[STEP 3/6] Training — SKIPPED (using cached model)")

    # ── 4. Interpretability ───────────────────────────────────────────────
    print("\n[STEP 4/6] Model Interpretability")
    from src.interpret import run_interpretation
    run_interpretation()

    # ── 5. Batch scoring ──────────────────────────────────────────────────
    print("\n[STEP 5/6] Batch Scoring — Historical Customers")
    from src.predict import score_customers, compute_roi, update_risk_table
    scored = score_customers(df)
    roi    = compute_roi(scored)
    update_risk_table(scored)

    # ── 6. Print segment breakdown ────────────────────────────────────────
    print("\n  Risk Segment Breakdown:")
    seg_counts = scored["risk_segment"].value_counts()
    for seg in ["High", "Medium", "Low"]:
        n = seg_counts.get(seg, 0)
        print(f"    {seg:8s}: {n:5,}  ({n/len(scored):.1%})")

    # ── 7. Daily pipeline simulation ──────────────────────────────────────
    print(f"\n[STEP 6/6] Daily Pipeline Simulation ({args.days} days)")
    from src.daily_pipeline import simulate_days
    simulate_days(n_days=args.days)

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "█"*60)
    print(f"  PIPELINE COMPLETE  |  {elapsed:.1f}s total")
    print("█"*60)
    print("\n  Deliverables:")
    print(f"    - EDA charts       → reports/")
    print(f"    - Trained models   → models/")
    print(f"    - Business insights → reports/business_insights.txt")
    print(f"    - Churn risk table  → data/churn_risk_scores.csv")
    print(f"    - Pipeline logs     → data/pipeline_run_log.csv")
    print("\n  Launch dashboard:")
    print("    streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    main()
