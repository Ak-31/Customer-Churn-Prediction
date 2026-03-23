"""
src/data_generator.py
─────────────────────
Generates a realistic synthetic Telco Customer Churn dataset that mirrors
the structure of the Kaggle Telco dataset.  Used when the real dataset
is not present, and also for the daily-ingestion simulation.

Key design decisions
────────────────────
* Churn probability is driven by contract type, tenure, and monthly charges
  so that the relationships a real model would learn are preserved.
* All categorical options match the original Kaggle column names exactly,
  so downstream preprocessing works unchanged whether data is real or synthetic.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── reproducibility ────────────────────────────────────────────────────────
RNG = np.random.default_rng(seed=42)


def _sample(choices, p, size):
    """Utility: weighted random sample from a list."""
    return RNG.choice(choices, p=p, size=size)


def generate_telco_data(n: int = 7043, churn_base_rate: float = 0.265,
                        start_id: int = 1) -> pd.DataFrame:
    """
    Generate n synthetic Telco customer records.

    Parameters
    ----------
    n             : number of rows
    churn_base_rate: approximate overall churn rate
    start_id      : integer offset so daily chunks have unique customer IDs

    Returns
    -------
    pd.DataFrame with the same schema as the Kaggle Telco dataset.
    """
    # ── demographics ──────────────────────────────────────────────────────
    gender      = _sample(["Male", "Female"], p=[0.50, 0.50], size=n)
    senior      = RNG.binomial(1, 0.162, n)  # 16 % senior
    partner     = _sample(["Yes", "No"], p=[0.484, 0.516], size=n)
    dependents  = np.where(partner == "Yes",
                           _sample(["Yes", "No"], p=[0.40, 0.60], size=n),
                           _sample(["Yes", "No"], p=[0.10, 0.90], size=n))

    # ── contract & account ────────────────────────────────────────────────
    contract    = _sample(
        ["Month-to-month", "One year", "Two year"],
        p=[0.55, 0.24, 0.21], size=n
    )
    tenure_map  = {
        "Month-to-month": lambda: RNG.integers(1, 24, n),
        "One year":        lambda: RNG.integers(12, 48, n),
        "Two year":        lambda: RNG.integers(24, 72, n),
    }
    tenure = np.array([tenure_map[c]()[i] for i, c in enumerate(contract)])

    paperless   = _sample(["Yes", "No"], p=[0.592, 0.408], size=n)
    payment     = _sample(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        p=[0.336, 0.228, 0.218, 0.218], size=n
    )

    # ── services ──────────────────────────────────────────────────────────
    phone       = _sample(["Yes", "No"], p=[0.904, 0.096], size=n)
    multi_lines = np.where(
        phone == "Yes",
        _sample(["Yes", "No"], p=[0.536, 0.464], size=n),
        "No phone service"
    )
    internet    = _sample(
        ["DSL", "Fiber optic", "No"],
        p=[0.343, 0.439, 0.218], size=n
    )

    def internet_addon(yes_p=0.29):
        addon = []
        for svc in internet:
            if svc == "No":
                addon.append("No internet service")
            else:
                addon.append(_sample(["Yes", "No"], p=[yes_p, 1 - yes_p], size=1)[0])
        return np.array(addon)

    online_sec   = internet_addon(0.285)
    online_back  = internet_addon(0.344)
    device_prot  = internet_addon(0.344)
    tech_supp    = internet_addon(0.289)
    streaming_tv = internet_addon(0.384)
    streaming_mv = internet_addon(0.388)

    # ── charges ───────────────────────────────────────────────────────────
    base_charge = np.where(internet == "Fiber optic", 70, 45)
    base_charge = np.where(internet == "No", 20, base_charge)
    phone_add   = np.where(phone == "Yes",
                           RNG.uniform(5, 20, n).astype(int), 0)
    monthly     = (base_charge + phone_add
                   + RNG.normal(0, 5, n).clip(-10, 10)).round(2)
    total       = (monthly * tenure + RNG.normal(0, 50, n).clip(-100, 100)).round(2)
    total       = np.where(total < 0, monthly, total)

    # ── churn label (semi-realistic propensity model) ──────────────────────
    logit = (
        -2.0
        + 1.8  * (contract == "Month-to-month").astype(float)
        + 0.6  * (internet == "Fiber optic").astype(float)
        - 0.03 * tenure
        + 0.02 * (monthly - 65)
        + 0.5  * (online_sec == "No").astype(float)
        + 0.4  * (payment == "Electronic check").astype(float)
        - 0.6  * (contract == "Two year").astype(float)
        + RNG.normal(0, 0.5, n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    # calibrate to target base rate
    threshold  = np.quantile(churn_prob, 1 - churn_base_rate)
    churn      = (churn_prob >= threshold).astype(int)

    # ── assemble DataFrame ────────────────────────────────────────────────
    ids = [f"CUST-{start_id + i:06d}" for i in range(n)]

    df = pd.DataFrame({
        "customerID":        ids,
        "gender":            gender,
        "SeniorCitizen":     senior,
        "Partner":           partner,
        "Dependents":        dependents,
        "tenure":            tenure,
        "PhoneService":      phone,
        "MultipleLines":     multi_lines,
        "InternetService":   internet,
        "OnlineSecurity":    online_sec,
        "OnlineBackup":      online_back,
        "DeviceProtection":  device_prot,
        "TechSupport":       tech_supp,
        "StreamingTV":       streaming_tv,
        "StreamingMovies":   streaming_mv,
        "Contract":          contract,
        "PaperlessBilling":  paperless,
        "PaymentMethod":     payment,
        "MonthlyCharges":    monthly,
        "TotalCharges":      total,
        "Churn":             np.where(churn == 1, "Yes", "No"),
    })
    return df


def generate_daily_batch(n: int = 50, offset_id: int = 100_000) -> pd.DataFrame:
    """
    Simulate a daily intake of new customers (no Churn label yet — unknown).
    The pipeline will score these and assign a churn risk.
    """
    df = generate_telco_data(n=n, churn_base_rate=0.265, start_id=offset_id)
    df.drop(columns=["Churn"], inplace=True)   # unknown at intake
    return df


if __name__ == "__main__":
    from config import HISTORICAL_DATA, DAILY_DATA, N_HISTORICAL, N_DAILY_NEW

    hist = generate_telco_data(n=N_HISTORICAL)
    hist.to_csv(HISTORICAL_DATA, index=False)
    print(f"[data_generator] Saved {len(hist):,} historical records → {HISTORICAL_DATA}")
    print(f"  Churn rate: {(hist['Churn']=='Yes').mean():.1%}")

    daily = generate_daily_batch(n=N_DAILY_NEW)
    daily.to_csv(DAILY_DATA, index=False)
    print(f"[data_generator] Saved {len(daily):,} daily-batch records → {DAILY_DATA}")
