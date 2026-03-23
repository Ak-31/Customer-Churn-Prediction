"""
dashboard/app.py — Customer Churn Intelligence Dashboard
Run:  streamlit run dashboard/app.py
"""

import json, sys, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Resolve ROOT relative to this file so paths are correct regardless of CWD
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    SCORED_TABLE, PIPELINE_LOG, MODEL_DIR, DATA_DIR,
    CLV, RETENTION_COST, RETENTION_RATE,
)

# ── Design tokens ──────────────────────────────────────────────────────────
BLUE        = "#1D4ED8"
BLUE_HOVER  = "#1E40AF"
BLUE_LIGHT  = "#EFF6FF"
BLUE_PALE   = "#DBEAFE"
BLUE_BORDER = "#BFDBFE"
NAVY        = "#1E3A5F"
RED         = "#DC2626"
RED_LIGHT   = "#FEE2E2"
AMBER       = "#D97706"
AMBER_LIGHT = "#FEF3C7"
GREEN       = "#15803D"
GREEN_LIGHT = "#DCFCE7"
TEXT        = "#111827"
TEXT_MID    = "#374151"
TEXT_MUTED  = "#6B7280"
BORDER      = "#E5E7EB"
BG          = "#FFFFFF"
BG_SOFT     = "#F9FAFB"
BG_ROW      = "#F3F4F6"

FEAT_LABELS = {
    "month_to_month_flag":          "Month-to-Month Contract",
    "avg_monthly_spend_per_tenure": "Spend / Tenure Month",
    "tenure":                       "Customer Tenure",
    "MonthlyCharges":               "Monthly Charges",
    "fiber_internet":               "Fiber Optic Internet",
    "electronic_check_flag":        "Electronic Check Payment",
    "has_no_protection":            "No Security / Protection",
    "TotalCharges":                 "Total Charges",
    "num_services":                 "Number of Services",
    "is_long_tenure":               "Long-Term Customer (>24 mo)",
    "SeniorCitizen":                "Senior Citizen",
    "charge_to_total_ratio":        "Charge-to-Total Ratio",
    "InternetService_Fiber optic":  "Fiber Optic Service",
    "Contract_Two year":            "Two-Year Contract",
    "Contract_One year":            "One-Year Contract",
    "PaymentMethod_Electronic check": "Electronic Check",
}

# ── Page config — must be first Streamlit call ─────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
/* ── page ── */
.stApp {{ background:{BG}; }}
.block-container {{
    padding:1.4rem 1.8rem 2rem !important;
    max-width:1300px;
}}

/* ── hide Streamlit default top padding/header ── */
[data-testid="stHeader"] {{ display:none !important; }}
[data-testid="stToolbar"] {{ display:none !important; }}
.stDeployButton {{ display:none !important; }}
#MainMenu {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ display:none; }}

/* ── sidebar ── */
[data-testid="stSidebar"] {{
    background:{BG_SOFT};
    border-right:1px solid {BORDER};
    min-width:240px !important;
    max-width:240px !important;
}}
[data-testid="stSidebar"] .stMarkdown p {{
    color:{TEXT_MID} !important;
    font-size:0.8rem !important;
}}

/* ── section labels ── */
.sec-lbl {{
    font-size:0.66rem; font-weight:600; color:{TEXT_MUTED};
    text-transform:uppercase; letter-spacing:0.08em;
    border-bottom:1px solid {BORDER};
    padding-bottom:6px; margin:20px 0 12px;
}}

/* ── KPI cards ── */
[data-testid="stMetric"] {{
    background:{BG} !important;
    border:1px solid {BORDER} !important;
    border-top:3px solid {BLUE} !important;
    border-radius:8px !important;
    padding:14px 18px 12px !important;
    transition:box-shadow .18s ease;
    height:100px;
}}
[data-testid="stMetric"]:hover {{
    box-shadow:0 4px 16px rgba(29,78,216,.09);
}}
[data-testid="stMetricLabel"] p {{
    color:{TEXT_MUTED} !important;
    font-size:0.67rem !important;
    font-weight:600 !important;
    text-transform:uppercase !important;
    letter-spacing:0.06em !important;
}}
[data-testid="stMetricValue"] {{
    color:{TEXT} !important;
    font-size:1.55rem !important;
    font-weight:700 !important;
    letter-spacing:-0.01em !important;
}}
[data-testid="stMetricDelta"] > div {{
    font-size:0.7rem !important;
}}

/* ── divider ── */
hr {{ border:none; border-top:1px solid {BORDER}; margin:18px 0; }}

/* ── download / action buttons ── */
.stDownloadButton > button {{
    background:{BLUE} !important; color:#fff !important;
    border:none !important; border-radius:6px !important;
    font-size:0.76rem !important; font-weight:500 !important;
    padding:6px 16px !important;
    transition:background .14s !important;
}}
.stDownloadButton > button:hover {{ background:{BLUE_HOVER} !important; }}
.stButton > button {{
    background:{BG} !important; color:{BLUE} !important;
    border:1px solid {BLUE_BORDER} !important;
    border-radius:6px !important; font-size:0.76rem !important;
    font-weight:500 !important; padding:5px 13px !important;
    transition:background .14s, border-color .14s !important;
}}
.stButton > button:hover {{
    background:{BLUE_LIGHT} !important; border-color:{BLUE} !important;
}}

/* ── sliders ── */
[data-testid="stSlider"] [role="slider"] {{ background:{BLUE} !important; }}
[data-testid="stSlider"] > div > div > div > div {{ background:{BLUE} !important; }}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    border-bottom:2px solid {BORDER} !important;
    gap:0 !important;
}}
.stTabs [data-baseweb="tab"] {{
    font-size:0.82rem !important;
    font-weight:500 !important;
    color:{TEXT_MUTED} !important;
    padding:8px 18px !important;
    border-bottom:2px solid transparent !important;
    margin-bottom:-2px !important;
    background:transparent !important;
}}
.stTabs [aria-selected="true"] {{
    color:{BLUE} !important;
    border-bottom:2px solid {BLUE} !important;
}}

/* ── info / success / warning ── */
[data-testid="stInfo"] {{
    background:{BLUE_LIGHT} !important;
    border-left:3px solid {BLUE} !important;
    color:{NAVY} !important; font-size:0.8rem !important;
}}
[data-testid="stSuccess"] p {{ font-size:0.8rem !important; }}
[data-testid="stWarning"] p {{ font-size:0.8rem !important; }}

/* ── multiselect tags ── */
[data-baseweb="tag"] {{
    background:{BLUE_LIGHT} !important;
    border:1px solid {BLUE_BORDER} !important;
}}
[data-baseweb="tag"] span {{ color:{BLUE} !important; font-size:0.74rem !important; }}

/* ── dataframe full-screen ── */
[data-testid="stDataFrame"] {{
    border:1px solid {BORDER} !important;
    border-radius:8px !important;
    width:100% !important;
}}
/* make fullscreen actually fill the dialog */
[data-testid="stDataFrameFullscreen"] {{
    width:100% !important;
    height:100% !important;
}}

/* ── widget labels ── */
label[data-testid="stWidgetLabel"] p {{
    font-size:0.76rem !important;
    font-weight:500 !important;
    color:{TEXT_MID} !important;
}}
.stCaption {{ font-size:0.7rem !important; color:{TEXT_MUTED} !important; }}

/* ── selectbox ── */
[data-testid="stSelectbox"] > div > div {{
    border:1px solid {BORDER} !important;
    border-radius:6px !important;
    font-size:0.82rem !important;
}}
[data-testid="stSelectbox"] > div > div:focus-within {{
    border-color:{BLUE} !important;
    box-shadow:0 0 0 2px {BLUE_PALE} !important;
}}

/* ── columns equal height ── */
[data-testid="column"] {{
    display:flex;
    flex-direction:column;
}}
</style>
""", unsafe_allow_html=True)


# ── Cached loaders ─────────────────────────────────────────────────────────
@st.cache_data(ttl=120, show_spinner=False)
def load_data() -> pd.DataFrame:
    if not SCORED_TABLE.exists():
        return pd.DataFrame()
    scored = pd.read_csv(SCORED_TABLE)
    hist_p = DATA_DIR / "telco_historical.csv"
    if hist_p.exists():
        hist = pd.read_csv(hist_p)[
            ["customerID", "PaymentMethod", "TotalCharges",
             "SeniorCitizen", "gender", "Partner"]
        ]
        scored = scored.merge(hist, on="customerID", how="left")
    return scored


@st.cache_data(ttl=60, show_spinner=False)
def load_log() -> pd.DataFrame:
    return pd.read_csv(PIPELINE_LOG) if PIPELINE_LOG.exists() else pd.DataFrame()


@st.cache_data(ttl=0, show_spinner=False)  # always fresh
def load_fi(model_name: str) -> dict:
    """Load feature importances for a specific model."""
    p = MODEL_DIR / "feature_importances.json"
    if not p.exists():
        return {}
    all_fi = json.load(open(p))
    # Return the requested model's importances, fallback chain
    return (all_fi.get(model_name)
            or all_fi.get("gradient_boosting")
            or all_fi.get("random_forest")
            or {})


@st.cache_data(ttl=0, show_spinner=False)
def load_metrics() -> dict:
    p = MODEL_DIR / "metrics.json"
    return json.load(open(p)) if p.exists() else {}


@st.cache_resource(show_spinner=False)
def load_model_artifact(model_name: str):
    """Load a specific model pkl by name."""
    # Try model-specific file first, then best_model
    specific = MODEL_DIR / f"{model_name}.pkl"
    fallback  = MODEL_DIR / "best_model.pkl"
    thr_path  = MODEL_DIR / "best_threshold.pkl"
    path = specific if specific.exists() else fallback
    if not path.exists():
        return None, None
    return joblib.load(path), (joblib.load(thr_path) if thr_path.exists() else 0.5)


# ── Filter helper ──────────────────────────────────────────────────────────
def apply_filters(df, contract, payment, internet, risks, tenure_r, min_prob):
    m = pd.Series(True, index=df.index)
    if risks:
        m &= df["risk_segment"].isin(risks)
    if contract != "All":
        m &= df["Contract"] == contract
    if payment != "All" and "PaymentMethod" in df.columns:
        m &= df["PaymentMethod"] == payment
    if internet != "All":
        m &= df["InternetService"] == internet
    m &= df["tenure"].between(tenure_r[0], tenure_r[1])
    m &= df["churn_probability"] >= min_prob
    return df[m].reset_index(drop=True)


# ── Sidebar ────────────────────────────────────────────────────────────────
def render_sidebar(df):
    sb = st.sidebar

    sb.markdown(f"<div style='font-size:.85rem;font-weight:700;color:{TEXT};"
                f"margin-bottom:14px;'>Filters</div>", unsafe_allow_html=True)

    risks = sb.multiselect(
        "Risk Level",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )

    min_prob = sb.slider("Min churn probability", 0.0, 1.0, 0.0, 0.05)

    sb.markdown("<hr style='margin:12px 0;'>", unsafe_allow_html=True)

    # ── All dropdowns — no scroll selection ──────────────────────────────
    contract_opts = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
    contract = sb.selectbox("Contract Type", contract_opts, index=0)

    pay_opts = ["All"]
    if "PaymentMethod" in df.columns:
        pay_opts += sorted(df["PaymentMethod"].dropna().unique().tolist())
    payment = sb.selectbox("Payment Method", pay_opts, index=0)

    internet_opts = ["All"] + sorted(df["InternetService"].dropna().unique().tolist())
    internet = sb.selectbox("Internet Service", internet_opts, index=0)

    t_min = int(df["tenure"].min())
    t_max = int(df["tenure"].max())
    tenure_r = sb.slider("Tenure (months)", t_min, t_max, (t_min, t_max))

    sb.markdown("<hr style='margin:12px 0;'>", unsafe_allow_html=True)

    # ── Model selector ────────────────────────────────────────────────────
    sb.markdown(f"<div style='font-size:.76rem;font-weight:600;color:{TEXT_MUTED};"
                f"text-transform:uppercase;letter-spacing:.06em;"
                f"margin-bottom:8px;'>Model</div>", unsafe_allow_html=True)

    met   = load_metrics()
    avail = [k for k in ["gradient_boosting", "random_forest", "logistic_regression"]
             if k in met and k != "best_model"]
    if not avail:
        avail = ["gradient_boosting"]
    display_names = {k: k.replace("_", " ").title() for k in avail}
    best    = met.get("best_model", avail[0])
    def_idx = avail.index(best) if best in avail else 0

    sel_model = sb.selectbox(
        "Active model",
        avail,
        index=def_idx,
        format_func=lambda k: display_names.get(k, k),
    )
    if sel_model is None:
        sel_model = avail[0]

    # Show metrics for selected model
    if sel_model in met:
        tm = met[sel_model].get("test_metrics", {})
        c1, c2, c3 = sb.columns(3)
        c1.metric("PR-AUC",    f"{tm.get('pr_auc', 0):.3f}")
        c2.metric("Recall",    f"{tm.get('recall', 0):.3f}")
        c3.metric("Prec.",     f"{tm.get('precision', 0):.3f}")

    sb.markdown("<hr style='margin:12px 0;'>", unsafe_allow_html=True)
    if sb.button("↻  Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    return risks, contract, payment, internet, tenure_r, min_prob, sel_model


# ── Header ─────────────────────────────────────────────────────────────────
def render_header(df, sel_model):
    last_refresh = "—"
    if not df.empty and "scored_at" in df.columns:
        last_refresh = df["scored_at"].max()

    lc, rc = st.columns([3, 1])
    with lc:
        st.markdown(f"""
<div style="padding-bottom:2px;">
  <span style="font-size:1.35rem;font-weight:700;color:{TEXT};
               letter-spacing:-.02em;">Customer Churn Intelligence</span>
  <span style="display:block;font-size:0.8rem;color:{TEXT_MUTED};margin-top:3px;">
    Monitor risk &nbsp;·&nbsp; Prioritise retention &nbsp;·&nbsp; Measure ROI
  </span>
</div>""", unsafe_allow_html=True)
    with rc:
        sel_model = sel_model or "gradient_boosting"
        met = load_metrics()
        model_label = sel_model.replace("_", " ").title()
        pr_auc = met.get(sel_model, {}).get("test_metrics", {}).get("pr_auc", 0)
        st.markdown(f"""
<div style="text-align:right;padding-top:4px;line-height:1.7;">
  <span style="font-size:0.66rem;font-weight:600;color:{TEXT_MUTED};
               text-transform:uppercase;letter-spacing:.06em;">Active model</span><br>
  <span style="font-size:0.82rem;color:{BLUE};font-weight:600;">{model_label}</span>
  <span style="font-size:0.75rem;color:{TEXT_MUTED};margin-left:6px;">PR-AUC {pr_auc:.3f}</span><br>
  <span style="font-size:0.7rem;color:{TEXT_MUTED};">Last scored: {last_refresh}</span>
</div>""", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)


# ── KPI row ────────────────────────────────────────────────────────────────
def render_kpis(df, full_df):
    st.markdown('<p class="sec-lbl">Overview</p>', unsafe_allow_html=True)

    n_total    = len(df)
    n_high     = int((df["risk_segment"] == "High").sum())
    n_med      = int((df["risk_segment"] == "Medium").sum())
    n_tgt      = n_high + n_med
    ret        = int(n_high * RETENTION_RATE)
    net_roi    = ret * CLV - n_tgt * RETENTION_COST
    churn_rate = float(df["predicted_churn"].mean()) if "predicted_churn" in df.columns else 0.0
    rev_risk   = n_high * CLV

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers",      f"{n_total:,}",
              delta=f"{n_total/max(len(full_df),1):.0%} of dataset"
              if len(df) < len(full_df) else None)
    c2.metric("Predicted Churn Rate", f"{churn_rate:.1%}",
              delta=f"{n_high:,} high-risk", delta_color="inverse")
    c3.metric("Revenue at Risk",      f"${rev_risk:,.0f}",
              delta=f"{n_high:,} customers × ${CLV} CLV", delta_color="inverse")
    c4.metric("Projected Net ROI",    f"${net_roi:,.0f}",
              delta=f"targeting {n_tgt:,} customers")


# ── HTML chart: Risk Distribution ──────────────────────────────────────────
def html_risk_dist(df) -> str:
    counts = df["risk_segment"].value_counts()
    total  = len(df)
    segs   = ["High", "Medium", "Low"]
    vals   = [int(counts.get(s, 0)) for s in segs]
    pcts   = [v / max(total, 1) * 100 for v in vals]
    colors = [RED, AMBER, GREEN]
    max_v  = max(vals) if any(v > 0 for v in vals) else 1

    bars = ""
    for seg, val, pct, col in zip(segs, vals, pcts, colors):
        w = val / max_v * 100
        bars += f"""
<div class="row" data-label="{seg}" data-val="{val}" data-pct="{pct:.1f}">
  <div class="lbl">{seg}</div>
  <div class="trk"><div class="fil" style="width:{w}%;background:{col}"></div></div>
  <div class="num" style="color:{col}">{val:,}</div>
  <div class="pct">{pct:.1f}%</div>
</div>"""

    return f"""<!DOCTYPE html><html><head>
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,sans-serif;}}
body{{background:#fff;padding:16px;}}
.ttl{{font-size:10.5px;font-weight:600;color:{TEXT};text-transform:uppercase;
      letter-spacing:.07em;margin-bottom:16px;}}
.row{{display:flex;align-items:center;gap:10px;padding:7px 8px;border-radius:5px;
      cursor:default;transition:background .12s;margin-bottom:5px;}}
.row:hover{{background:{BG_SOFT}}}
.lbl{{font-size:11px;font-weight:500;color:{TEXT_MID};width:52px;flex-shrink:0;}}
.trk{{flex:1;height:14px;background:{BG_ROW};border-radius:3px;overflow:hidden;}}
.fil{{height:100%;border-radius:3px;transition:opacity .12s;}}
.row:hover .fil{{opacity:.8}}
.num{{font-size:12px;font-weight:700;width:44px;text-align:right;flex-shrink:0;}}
.pct{{font-size:10px;color:{TEXT_MUTED};width:36px;text-align:right;flex-shrink:0;}}
#tip{{position:fixed;background:{NAVY};color:#fff;padding:7px 11px;
      border-radius:6px;font-size:11px;pointer-events:none;opacity:0;
      transition:opacity .12s;box-shadow:0 4px 14px rgba(0,0,0,.2);z-index:9;
      white-space:nowrap;line-height:1.6;}}
.foot{{font-size:9px;color:{TEXT_MUTED};margin-top:12px;
       border-top:1px solid {BORDER};padding-top:8px;}}
</style></head><body>
<div class="ttl">Churn Risk Distribution</div>
{bars}
<div class="foot">Filtered view: <strong>{total:,} customers</strong></div>
<div id="tip"></div>
<script>
const tip=document.getElementById('tip');
document.querySelectorAll('.row').forEach(r=>{{
  r.addEventListener('mousemove',e=>{{
    tip.innerHTML='<strong>'+r.dataset.label+' Risk</strong><br>'+
      parseInt(r.dataset.val).toLocaleString()+' customers · '+r.dataset.pct+'%';
    tip.style.opacity='1';
    tip.style.left=(e.clientX+14)+'px';
    tip.style.top=(e.clientY-10)+'px';
  }});
  r.addEventListener('mouseleave',()=>tip.style.opacity='0');
}});
</script></body></html>"""


# ── HTML chart: Churn Drivers ──────────────────────────────────────────────
def html_drivers(sel_model: str) -> str:
    fi_d = load_fi(sel_model)
    if not fi_d:
        return (f"<div style='padding:20px;font-size:12px;color:{TEXT_MUTED};"
                f"font-family:system-ui,sans-serif;'>"
                f"Feature importances not available for <em>{sel_model}</em>.<br>"
                f"Make sure training has completed and models/feature_importances.json exists.</div>")

    items  = sorted(fi_d.items(), key=lambda x: x[1], reverse=True)[:10]
    max_v  = items[0][1] if items else 1
    top3_v = items[min(2, len(items)-1)][1]

    rows = ""
    for feat, val in reversed(items):
        label   = FEAT_LABELS.get(feat, feat.replace("_", " ").title())
        w       = val / max_v * 100
        is_top  = val >= top3_v
        bar_col = BLUE if is_top else BLUE_PALE
        lbl_col = TEXT_MID if is_top else TEXT_MUTED
        rows += f"""
<div class="row" data-feat="{label}" data-val="{val:.4f}">
  <div class="lbl" style="color:{lbl_col}">{label}</div>
  <div class="trk"><div class="fil" style="width:{w}%;background:{bar_col}"></div></div>
  <div class="num" style="color:{lbl_col}">{val:.3f}</div>
</div>"""

    model_label = sel_model.replace("_", " ").title()
    return f"""<!DOCTYPE html><html><head>
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,sans-serif;}}
body{{background:#fff;padding:16px;}}
.ttl{{font-size:10.5px;font-weight:600;color:{TEXT};text-transform:uppercase;
      letter-spacing:.07em;margin-bottom:14px;}}
.row{{display:flex;align-items:center;gap:9px;padding:5px 8px;border-radius:5px;
      cursor:default;transition:background .12s;margin-bottom:3px;}}
.row:hover{{background:{BG_SOFT}}}
.lbl{{font-size:10px;font-weight:500;width:168px;flex-shrink:0;line-height:1.35;}}
.trk{{flex:1;height:11px;background:{BG_ROW};border-radius:3px;overflow:hidden;}}
.fil{{height:100%;border-radius:3px;transition:opacity .12s;}}
.row:hover .fil{{opacity:.76}}
.num{{font-size:10px;font-weight:600;color:{TEXT_MUTED};width:34px;
      text-align:right;flex-shrink:0;}}
#tip{{position:fixed;background:{NAVY};color:#fff;padding:7px 11px;
      border-radius:6px;font-size:11px;pointer-events:none;opacity:0;
      transition:opacity .12s;box-shadow:0 4px 14px rgba(0,0,0,.2);z-index:9;
      white-space:nowrap;line-height:1.6;}}
.foot{{font-size:9px;color:{TEXT_MUTED};margin-top:10px;
       border-top:1px solid {BORDER};padding-top:7px;}}
</style></head><body>
<div class="ttl">Top Churn Drivers</div>
{rows}
<div class="foot">Model: {model_label} · Gini feature importance · Darker = stronger driver</div>
<div id="tip"></div>
<script>
const tip=document.getElementById('tip');
document.querySelectorAll('.row').forEach(r=>{{
  r.addEventListener('mousemove',e=>{{
    tip.innerHTML='<strong>'+r.dataset.feat+'</strong><br>Importance: '+r.dataset.val;
    tip.style.opacity='1';
    tip.style.left=(e.clientX+14)+'px';
    tip.style.top=(e.clientY-10)+'px';
  }});
  r.addEventListener('mouseleave',()=>tip.style.opacity='0');
}});
</script></body></html>"""


# ── Customer table ─────────────────────────────────────────────────────────
def render_table(df):
    st.markdown('<p class="sec-lbl">Customer Risk Table</p>', unsafe_allow_html=True)

    show_cols = [c for c in [
        "customerID", "churn_probability", "risk_segment",
        "Contract", "tenure", "MonthlyCharges", "InternetService",
        "PaymentMethod", "recommended_action", "expected_roi",
    ] if c in df.columns]

    disp = df[show_cols].copy().sort_values("churn_probability", ascending=False)
    disp["churn_probability"] = disp["churn_probability"].map(lambda x: f"{x:.1%}")
    disp["MonthlyCharges"]    = disp["MonthlyCharges"].map(lambda x: f"${x:.0f}")
    disp["expected_roi"]      = disp["expected_roi"].map(lambda x: f"${x:.0f}")

    rename = {
        "customerID":        "Customer ID",
        "churn_probability": "Churn Prob.",
        "risk_segment":      "Risk Level",
        "Contract":          "Contract",
        "tenure":            "Tenure (mo)",
        "MonthlyCharges":    "Monthly $",
        "InternetService":   "Internet",
        "PaymentMethod":     "Payment",
        "recommended_action":"Recommended Action",
        "expected_roi":      "ROI Est.",
    }
    disp = disp.rename(columns={k: v for k, v in rename.items() if k in disp.columns})

    # Use native Streamlit dataframe — full-screen button auto-added by Streamlit
    # Setting height=None lets it grow; explicit height caps it in normal view
    st.dataframe(
        disp,
        use_container_width=True,
        height=400,
        hide_index=True,
        column_config={
            "Risk Level":         st.column_config.TextColumn(width="small"),
            "Churn Prob.":        st.column_config.TextColumn(width="small"),
            "Tenure (mo)":        st.column_config.NumberColumn(width="small"),
            "Monthly $":          st.column_config.TextColumn(width="small"),
            "Recommended Action": st.column_config.TextColumn(width="large"),
        },
    )

    c1, c2, _ = st.columns([1, 1, 6])
    c1.download_button(
        "Export CSV",
        data=disp.to_csv(index=False).encode(),
        file_name="churn_risk_filtered.csv",
        mime="text/csv",
    )
    c2.caption(f"{len(disp):,} rows shown")


# ── What-If ────────────────────────────────────────────────────────────────
def render_whatif(df, sel_model):
    st.markdown('<p class="sec-lbl">What-If Simulator</p>', unsafe_allow_html=True)

    tab_roi, tab_score = st.tabs(["Campaign ROI", "Customer Score Simulator"])

    # Tab 1 ── Campaign ROI
    with tab_roi:
        s1, s2, s3 = st.columns(3)
        clv_s  = s1.slider("Customer CLV ($)",    100, 2000, CLV,                     50)
        cost_s = s2.slider("Cost per contact ($)",  10,  200, RETENTION_COST,            5)
        rate_s = s3.slider("Retention rate (%)",     5,   60, int(RETENTION_RATE * 100), 5) / 100

        n_h = int((df["risk_segment"] == "High").sum())
        n_m = int((df["risk_segment"] == "Medium").sum())
        k1, k2, _ = st.columns([1, 1, 4])
        t_h = k1.checkbox("Include High-Risk",   value=True)
        t_m = k2.checkbox("Include Medium-Risk", value=False)

        tgt = (n_h if t_h else 0) + (n_m if t_m else 0)
        ret = int(n_h * rate_s) * int(t_h) + int(n_m * rate_s * 0.5) * int(t_m)
        sv  = ret * clv_s
        cc  = tgt * cost_s
        net = sv - cc
        roi = (net / max(cc, 1)) * 100
        nc  = GREEN if net >= 0 else RED

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Targeted",      f"{tgt:,}")
        r2.metric("Est. Retained", f"{ret:,}")
        r3.metric("Revenue Saved", f"${sv:,.0f}")
        r4.metric("Net ROI",       f"${net:,.0f}", delta=f"{roi:+.0f}%")

        st.markdown(f"""
<div style="margin-top:8px;font-size:0.71rem;color:{NAVY};
            background:{BLUE_LIGHT};border:1px solid {BLUE_BORDER};
            border-radius:6px;padding:8px 12px;">
  Assumptions: CLV = ${clv_s} &nbsp;·&nbsp; Cost = ${cost_s}/customer &nbsp;·&nbsp;
  High-risk retention = {rate_s:.0%} &nbsp;·&nbsp; Medium-risk at 50% of that
</div>""", unsafe_allow_html=True)

    # Tab 2 ── Customer Score Simulator
    with tab_score:
        model, threshold = load_model_artifact(sel_model)
        if model is None:
            st.info("Model artifact not found. Run `python run_pipeline.py` first.")
            return

        hist_path = DATA_DIR / "telco_historical.csv"
        if not hist_path.exists():
            st.info("Historical data not found.")
            return
        hist = pd.read_csv(hist_path)

        high_risk = df[df["risk_segment"] == "High"][
            ["customerID", "churn_probability"]].head(60)
        if high_risk.empty:
            st.info("No high-risk customers in the current filter. Widen your filters.")
            return

        opts = {
            f"{r['customerID']}  —  {r['churn_probability']:.1%}": r["customerID"]
            for _, r in high_risk.iterrows()
        }
        sel_label = st.selectbox("Select a customer to simulate", list(opts.keys()))
        sel_id    = opts[sel_label]
        base_row  = hist[hist["customerID"] == sel_id].copy()

        if base_row.empty:
            st.caption("Customer not found in historical data.")
            return

        st.caption("Adjust features below — predicted probability recalculates live.")

        orig_monthly  = float(base_row["MonthlyCharges"].values[0])
        orig_tenure   = int(base_row["tenure"].values[0])
        orig_contract = str(base_row["Contract"].values[0])
        contract_opts = ["Month-to-month", "One year", "Two year"]

        sc1, sc2, sc3 = st.columns(3)
        sim_monthly  = sc1.slider("Monthly Charges ($)", 10.0, 150.0,
                                   round(orig_monthly, 1), 1.0)
        sim_tenure   = sc2.slider("Tenure (months)", 1, 72, orig_tenure)
        sim_contract = sc3.selectbox(
            "Contract Type", contract_opts,
            index=contract_opts.index(orig_contract)
                  if orig_contract in contract_opts else 0,
        )

        sim_row = base_row.copy()
        sim_row["MonthlyCharges"] = sim_monthly
        sim_row["tenure"]         = sim_tenure
        sim_row["Contract"]       = sim_contract
        sim_row["TotalCharges"]   = sim_monthly * sim_tenure

        try:
            from src.preprocessing import prepare_X_y
            X_o, _ = prepare_X_y(base_row)
            X_s, _ = prepare_X_y(sim_row)
            p_o    = float(model.predict_proba(X_o)[0, 1])
            p_s    = float(model.predict_proba(X_s)[0, 1])
            delta  = p_s - p_o
            d_col  = GREEN if delta < 0 else RED
            d_sym  = "▼" if delta < 0 else "▲"

            pr1, pr2, pr3 = st.columns(3)
            pr1.metric("Original Probability", f"{p_o:.1%}")
            pr2.metric("Simulated Probability", f"{p_s:.1%}",
                       delta=f"{d_sym} {abs(delta):.1%}",
                       delta_color="inverse" if delta < 0 else "normal")
            pr3.metric("Risk Change", f"{abs(delta):.1%}",
                       delta="Reduced" if delta < 0 else "Increased",
                       delta_color="normal" if delta < 0 else "inverse")

            if abs(delta) > 0.04:
                direction = "reduces" if delta < 0 else "increases"
                msg = (f"Setting **{sim_contract}** contract, tenure **{sim_tenure} mo**, "
                       f"charges **${sim_monthly:.0f}/mo** **{direction}** churn probability "
                       f"from **{p_o:.1%}** → **{p_s:.1%}** ({abs(delta):.1%} shift).")
                st.success(msg) if delta < 0 else st.warning(msg)

        except Exception as e:
            st.error(f"Simulation error: {e}")


# ── Pipeline Health (dynamic — live log data) ──────────────────────────────
def render_pipeline(log):
    st.markdown('<p class="sec-lbl">Pipeline Health</p>', unsafe_allow_html=True)

    log = log.copy().tail(30).reset_index(drop=True)
    dates = log["run_date"].tolist()
    xs    = list(range(len(dates)))

    # ── Summary metrics row ────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Runs",       f"{len(log):,}")
    m2.metric("Avg High-Risk/day", f"{log['n_high_risk'].mean():.0f}")
    m3.metric("Total Net ROI",    f"${log['net_roi'].sum():,.0f}")
    m4.metric("Avg Run Time",     f"{log['elapsed_sec'].mean():.2f}s")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Trend charts ───────────────────────────────────────────────────────
    def make_chart(series_cfg, title, y_fmt=None, bar=False):
        fig, ax = plt.subplots(figsize=(5.4, 2.5))
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_color(BORDER); sp.set_linewidth(0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=TEXT_MUTED, labelsize=6.5)
        ax.grid(axis="y", color=BORDER, linewidth=0.55, linestyle="--", alpha=0.7)
        ax.set_xticks(xs[::max(1, len(xs)//7)])
        ax.set_xticklabels(
            [dates[i] for i in xs[::max(1, len(xs)//7)]],
            rotation=35, ha="right", fontsize=6.5, color=TEXT_MUTED
        )

        for vals, col, lbl in series_cfg:
            if bar:
                clrs = [col if v >= 0 else RED for v in vals]
                ax.bar(xs, vals, color=clrs, width=0.6,
                       edgecolor=BG, linewidth=0.4)
                ax.axhline(0, color=BORDER, linewidth=0.8)
            else:
                ax.fill_between(xs, vals, alpha=0.09, color=col)
                ax.plot(xs, vals, color=col, linewidth=1.7, label=lbl,
                        marker="o", markersize=2.8,
                        markerfacecolor=col, markeredgecolor=BG,
                        markeredgewidth=1)

        ax.set_title(title, fontsize=9.5, fontweight="600",
                     color=TEXT, loc="left", pad=7)
        if y_fmt:
            ax.yaxis.set_major_formatter(y_fmt)
        if len(series_cfg) > 1:
            ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXT_MID,
                      loc="upper right")
        fig.tight_layout(pad=0.4)
        return fig

    # ── Row 1: risk counts + ROI ───────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        fig = make_chart(
            [(log["n_high_risk"].tolist(),   RED,   "High"),
             (log["n_medium_risk"].tolist(), AMBER, "Medium")],
            "Daily risk counts",
        )
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    with c2:
        fig = make_chart(
            [(log["net_roi"].tolist(), BLUE, "Net ROI")],
            "Daily net ROI ($)",
            y_fmt=mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"),
            bar=True,
        )
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    # ── Row 2: rows processed + elapsed time ──────────────────────────────
    c3, c4 = st.columns(2)
    with c3:
        fig = make_chart(
            [(log["rows_processed"].tolist(), BLUE, "Rows")],
            "Rows processed per run",
        )
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    with c4:
        fig = make_chart(
            [(log["elapsed_sec"].tolist(), GREEN, "Time (s)")],
            "Pipeline execution time (s)",
        )
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    # ── Log table ──────────────────────────────────────────────────────────
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    cols = [c for c in ["run_date", "rows_processed", "n_high_risk",
                         "n_medium_risk", "n_low_risk",
                         "est_retained", "net_roi", "elapsed_sec"]
            if c in log.columns]
    tbl = log[cols].copy()
    tbl.columns = [c.replace("_", " ").title() for c in tbl.columns]
    st.dataframe(tbl, use_container_width=True, height=260, hide_index=True)


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    full_df = load_data()
    if full_df.empty:
        st.error("No scored data found. Run `python run_pipeline.py` first.")
        st.stop()

    # Sidebar — get filter state + selected model
    risks, contract, payment, internet, tenure_r, min_prob, sel_model = render_sidebar(full_df)

    # Apply filters
    df = apply_filters(full_df, contract, payment, internet, risks, tenure_r, min_prob)

    # Header (no blank gap — stHeader is hidden via CSS)
    render_header(full_df, sel_model)

    # KPIs
    render_kpis(df, full_df)
    st.markdown("<hr>", unsafe_allow_html=True)

    # Charts — equal-height columns with fixed ratio
    st.markdown('<p class="sec-lbl">Analysis</p>', unsafe_allow_html=True)
    col_l, col_r = st.columns([5, 7])   # fixed ratio, uniform height
    with col_l:
        components.html(html_risk_dist(df), height=220, scrolling=False)
    with col_r:
        components.html(html_drivers(sel_model), height=295, scrolling=False)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Customer table
    render_table(df)
    st.markdown("<hr>", unsafe_allow_html=True)

    # What-If
    render_whatif(df, sel_model)

    # Pipeline health
    log = load_log()
    if not log.empty:
        st.markdown("<hr>", unsafe_allow_html=True)
        render_pipeline(log)

    # Footer
    st.markdown(f"""
<div style="margin-top:32px;padding-top:12px;border-top:1px solid {BORDER};
            font-size:0.69rem;color:{TEXT_MUTED};
            display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;">
  <span>scikit-learn · Streamlit · Matplotlib</span>
  <span>CLV = ${CLV} · Retention cost = ${RETENTION_COST}/customer · Success rate = {RETENTION_RATE:.0%}</span>
</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
