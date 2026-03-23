"""
src/eda.py
──────────
Exploratory Data Analysis with a business lens.
Generates and saves publication-quality charts to reports/.
Prints an actionable insight summary.

Chart catalogue
───────────────
  1. Churn rate by contract type
  2. Churn rate by internet service
  3. Churn rate by payment method
  4. Tenure distribution — churners vs. non-churners
  5. Monthly charges distribution — churners vs. non-churners
  6. Churn rate by number of services
  7. Correlation heatmap (numerical features)
  8. Overall churn KPI card
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import REPORT_DIR

# ── House style ────────────────────────────────────────────────────────────
PALETTE   = {"No": "#4CAF50", "Yes": "#EF5350"}
ACCENT    = "#6C63FF"
DARK      = "#1E1E2E"
LIGHT_BG  = "#F8F9FA"
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": LIGHT_BG,
    "axes.facecolor":   LIGHT_BG,
    "font.family":      "DejaVu Sans",
})


# ─── helpers ──────────────────────────────────────────────────────────────
def _save(fig, name):
    path = REPORT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [eda] Saved → {path.name}")
    return path


def churn_rate_by_category(df, col, title, filename, top_n=None):
    """Grouped bar: category on x-axis, churn rate on y-axis."""
    rates = (df.groupby(col)["Churn"]
               .apply(lambda s: (s == "Yes").mean())
               .sort_values(ascending=False))
    if top_n:
        rates = rates.head(top_n)

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [ACCENT if r > rates.mean() else "#90CAF9" for r in rates]
    bars = ax.bar(rates.index, rates.values * 100, color=colors, edgecolor="white",
                  linewidth=0.6, width=0.6)

    # Annotate bars
    for bar, val in zip(bars, rates.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1%}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Overall average line
    ax.axhline(rates.mean() * 100, color="#FF8F00", linestyle="--",
               linewidth=1.2, label=f"Avg {rates.mean():.1%}")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xlabel(col)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8)
    ax.set_ylim(0, min(rates.max() * 100 * 1.3, 100))
    fig.tight_layout()
    return _save(fig, filename)


def tenure_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, color in [("No", "#4CAF50"), ("Yes", "#EF5350")]:
        subset = df[df["Churn"] == label]["tenure"]
        ax.hist(subset, bins=30, alpha=0.65, label=f"Churn={label}",
                color=color, edgecolor="white")
    ax.set_title("Tenure Distribution — Churners vs. Non-Churners",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Count")
    ax.legend()

    # Add mean lines
    for label, color in [("No", "#2E7D32"), ("Yes", "#C62828")]:
        mean = df[df["Churn"] == label]["tenure"].mean()
        ax.axvline(mean, color=color, linestyle="--", linewidth=1.5,
                   label=f"Mean ({label}): {mean:.0f}m")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "tenure_distribution")


def charges_boxplot(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["MonthlyCharges", "TotalCharges"]):
        data = [df[df["Churn"] == c][col].values for c in ["No", "Yes"]]
        bp = ax.boxplot(data, labels=["Non-Churner", "Churner"],
                        patch_artist=True, notch=False,
                        medianprops=dict(color="white", linewidth=2))
        bp["boxes"][0].set_facecolor("#4CAF50")
        bp["boxes"][1].set_facecolor("#EF5350")
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_ylabel("$ Charges")
    fig.suptitle("Monthly & Total Charges by Churn Status",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, "charges_boxplot")


def correlation_heatmap(df):
    df_num = df.copy()
    df_num["Churn_bin"] = (df_num["Churn"] == "Yes").astype(int)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges",
                "SeniorCitizen", "Churn_bin"]
    corr = df_num[num_cols].corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, vmin=-1, vmax=1,
                linewidths=0.5, ax=ax,
                annot_kws={"size": 10})
    ax.set_title("Correlation Heatmap — Numerical Features",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "correlation_heatmap")


def services_churn_rate(df):
    """Churn rate vs. number of active services."""
    df2 = df.copy()
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]
    df2["num_services"] = df2[service_cols].apply(
        lambda row: (row == "Yes").sum(), axis=1
    )
    rates = (df2.groupby("num_services")["Churn"]
               .apply(lambda s: (s == "Yes").mean()) * 100)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rates.index, rates.values, marker="o", color=ACCENT,
            linewidth=2, markersize=7, markerfacecolor="white",
            markeredgewidth=2)
    ax.fill_between(rates.index, rates.values, alpha=0.1, color=ACCENT)
    ax.set_title("Churn Rate vs. Number of Active Services",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Services Subscribed")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xticks(rates.index)
    fig.tight_layout()
    return _save(fig, "services_churn_rate")


def overall_kpi_card(df):
    """Single summary figure with key churn KPIs."""
    churners  = (df["Churn"] == "Yes")
    churn_pct = churners.mean()
    avg_tenure_ch  = df[churners]["tenure"].mean()
    avg_tenure_nch = df[~churners]["tenure"].mean()
    avg_monthly_ch = df[churners]["MonthlyCharges"].mean()
    mo2mo_churn    = (df[df["Contract"] == "Month-to-month"]["Churn"] == "Yes").mean()
    annual_churn   = (df[df["Contract"] == "Two year"]["Churn"] == "Yes").mean()

    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    fig.suptitle("Executive KPI Summary — Churn Dataset",
                 fontsize=15, fontweight="bold", y=1.01)

    kpis = [
        ("Overall\nChurn Rate",    f"{churn_pct:.1%}",  "#EF5350"),
        ("Avg Tenure\n(Churners)", f"{avg_tenure_ch:.0f} mo", "#FF8F00"),
        ("Avg Tenure\n(Retained)", f"{avg_tenure_nch:.0f} mo", "#4CAF50"),
        ("Avg Monthly\nCharges (Churners)", f"${avg_monthly_ch:.0f}", "#6C63FF"),
        ("Month-to-Month\nChurn Rate", f"{mo2mo_churn:.1%}", "#F06292"),
        ("Two-Year\nChurn Rate",   f"{annual_churn:.1%}", "#26A69A"),
    ]

    for ax, (label, value, color) in zip(axes.flat, kpis):
        ax.set_facecolor(LIGHT_BG)
        ax.text(0.5, 0.60, value, transform=ax.transAxes,
                ha="center", va="center", fontsize=22,
                fontweight="bold", color=color)
        ax.text(0.5, 0.20, label, transform=ax.transAxes,
                ha="center", va="center", fontsize=10, color=DARK)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
            spine.set_edgecolor(color)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    return _save(fig, "kpi_summary")


# ── Main EDA runner ────────────────────────────────────────────────────────
def run_eda(df):
    """Execute full EDA suite and print insight bullets."""
    print("\n" + "="*60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("="*60)

    paths = []
    paths.append(overall_kpi_card(df))
    paths.append(churn_rate_by_category(
        df, "Contract", "Churn Rate by Contract Type", "churn_by_contract"))
    paths.append(churn_rate_by_category(
        df, "InternetService", "Churn Rate by Internet Service", "churn_by_internet"))
    paths.append(churn_rate_by_category(
        df, "PaymentMethod", "Churn Rate by Payment Method", "churn_by_payment"))
    paths.append(tenure_distribution(df))
    paths.append(charges_boxplot(df))
    paths.append(correlation_heatmap(df))
    paths.append(services_churn_rate(df))

    # ── Compute and print actionable insights ─────────────────────────────
    churners  = df[df["Churn"] == "Yes"]
    non_ch    = df[df["Churn"] == "No"]
    mo2mo_r   = (df[df["Contract"] == "Month-to-month"]["Churn"] == "Yes").mean()
    annual_r  = (df[df["Contract"] == "Two year"]["Churn"] == "Yes").mean()
    fiber_r   = (df[df["InternetService"] == "Fiber optic"]["Churn"] == "Yes").mean()
    dsl_r     = (df[df["InternetService"] == "DSL"]["Churn"] == "Yes").mean()
    echeck_r  = (df[df["PaymentMethod"] == "Electronic check"]["Churn"] == "Yes").mean()
    no_sec_r  = (df[df["OnlineSecurity"] == "No"]["Churn"] == "Yes").mean()
    sec_r     = (df[df["OnlineSecurity"] == "Yes"]["Churn"] == "Yes").mean()

    insights = f"""
KEY BUSINESS INSIGHTS FROM EDA
═══════════════════════════════════════════════════════════

1. CONTRACT TYPE IS THE DOMINANT CHURN DRIVER
   Month-to-month customers churn at {mo2mo_r:.0%} vs. {annual_r:.0%} for
   two-year contracts — a {mo2mo_r/annual_r:.0f}x difference.
   → Opportunity: incentivise contract upgrades with a 10% discount.

2. FIBER OPTIC CUSTOMERS ARE AT ELEVATED RISK
   Fiber optic churn = {fiber_r:.0%} vs. DSL = {dsl_r:.0%}.
   Higher monthly charges create more price sensitivity.
   → Opportunity: loyalty pricing or service SLA guarantees for fiber.

3. CHURNERS LEAVE EARLY — TENURE IS A LEADING INDICATOR
   Avg tenure at churn: {churners['tenure'].mean():.0f} months vs.
   {non_ch['tenure'].mean():.0f} months for retained customers.
   → Opportunity: trigger retention outreach at months 3, 6, and 12.

4. ELECTRONIC CHECK PAYERS ARE HIGH-RISK
   Churn rate for electronic check = {echeck_r:.0%} — the highest
   among all payment methods.
   → Opportunity: auto-payment enrollment campaign could reduce churn.

5. ONLINE SECURITY IS A PROTECTIVE FACTOR
   No online security → {no_sec_r:.0%} churn.
   With online security → {sec_r:.0%} churn.
   → Opportunity: bundle online security as a free trial for at-risk customers.
"""
    print(insights)

    with open(REPORT_DIR / "eda_insights.txt", "w") as f:
        f.write(insights)

    return paths


if __name__ == "__main__":
    from config import HISTORICAL_DATA
    from src.data_generator import generate_telco_data

    if not HISTORICAL_DATA.exists():
        df = generate_telco_data()
        df.to_csv(HISTORICAL_DATA, index=False)
    else:
        df = pd.read_csv(HISTORICAL_DATA)

    run_eda(df)
