# 📉 Customer Churn Prediction — End-to-End ML Pipeline

> **Business goal:** Reduce monthly customer churn by 10% through early identification of at-risk customers and targeted retention campaigns. Average CLV = $500.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn joblib streamlit

# 2. Run the full pipeline (data → EDA → train → score → simulate)
python run_pipeline.py

# 3. Launch the dashboard
streamlit run dashboard/app.py

# 4. Simulate 30 days of daily ingestion
python -m src.daily_pipeline --days 30
```

---

## 📁 Project Structure

```
churn_project/
├── config.py                   # Central config — all constants live here
├── run_pipeline.py             # Master orchestrator (run this first)
│
├── src/
│   ├── data_generator.py       # Synthetic Telco dataset generator
│   ├── preprocessing.py        # Cleaning, feature engineering, encoding
│   ├── eda.py                  # EDA charts + actionable insights
│   ├── train.py                # Model training: LogReg / RF / GradBoost
│   ├── interpret.py            # Feature importance + business narrative
│   ├── predict.py              # Batch scoring + ROI calculator
│   └── daily_pipeline.py       # MLOps: daily ingestion + drift monitor
│
├── dashboard/
│   └── app.py                  # Streamlit interactive dashboard
│
├── data/
│   ├── telco_historical.csv    # Generated training data (7,043 rows)
│   ├── churn_risk_scores.csv   # Output: scored customer table
│   └── pipeline_run_log.csv    # MLOps: run history + metrics
│
├── models/
│   ├── best_model.pkl          # Serialised best pipeline
│   ├── best_threshold.pkl      # Business-optimised decision threshold
│   ├── preprocessor.pkl        # Fitted ColumnTransformer
│   ├── metrics.json            # All model metrics
│   └── feature_importances.json
│
└── reports/
    ├── kpi_summary.png
    ├── churn_by_contract.png
    ├── churn_by_internet.png
    ├── churn_by_payment.png
    ├── tenure_distribution.png
    ├── charges_boxplot.png
    ├── correlation_heatmap.png
    ├── services_churn_rate.png
    ├── feature_importance_bar.png
    ├── eda_insights.txt
    └── business_insights.txt
```

---

## 🏗️ Architecture

```
Raw Data
   │
   ▼
data_generator.py  ──→  telco_historical.csv
   │
   ▼
preprocessing.py   ──→  Feature engineering + encoding + scaling
   │            (clean → engineer → encode → ColumnTransformer)
   ▼
train.py           ──→  LogReg | RandomForest | GradientBoosting
   │            (RandomizedSearchCV + threshold optimisation)
   ▼
predict.py         ──→  churn_probability | risk_segment | action | ROI
   │
   ▼
daily_pipeline.py  ──→  Batch ingest → score → upsert → log → drift check
   │
   ▼
dashboard/app.py   ──→  Streamlit: KPIs + charts + table + what-if + health
```

---

## 📊 Model Performance

| Model               | PR-AUC | Recall | Precision | F1   |
|---------------------|--------|--------|-----------|------|
| Gradient Boosting   | 0.953  | 0.928  | 0.794     | 0.856 |
| Logistic Regression | 0.951  | 0.947  | 0.785     | 0.858 |
| Random Forest       | 0.945  | 0.920  | 0.811     | 0.862 |

**Business SLA met:** Recall ≥ 70% @ Precision ≥ 60% ✅

### Why PR-AUC over ROC-AUC?
With ~26.5% churn rate, the dataset is imbalanced. PR-AUC focuses on the minority class (churners) and is more informative than ROC-AUC which can look deceptively good on imbalanced data.

### Class Imbalance Handling
`class_weight='balanced'` was chosen over SMOTE because:
- No synthetic sample inflation
- Works natively in sklearn Pipeline
- Achieves equivalent recall at lower computational cost
- Documented that SMOTE can introduce noise in high-dimensional spaces

---

## 🔍 Key EDA Insights

1. **Contract type** — Month-to-month customers churn at 49% vs. ~0% for 2-year contracts. Single strongest signal.
2. **Fiber optic** — 48% churn rate vs. 16% for DSL. Higher charges = higher price sensitivity.
3. **Tenure** — Churners leave after avg 11 months vs. 29 months for retained. Early intervention window: months 3, 6, 12.
4. **Electronic check** — 32% churn rate, highest payment method. Auto-pay migration opportunity.
5. **No online security** — 37% churn vs. 26% with security. Free trial bundle opportunity.

---

## 🎯 Retention Strategy

| Segment     | Threshold | Strategy                                        | Cost/Customer |
|-------------|-----------|--------------------------------------------------|---------------|
| High Risk   | >70%      | Personal call + 20% loyalty discount            | $50           |
| Medium Risk | 30–70%    | Email: tips + free Online Security trial (30d)  | $50           |
| Low Risk    | <30%      | Upsell: streaming bundle or device upgrade       | $0            |

### ROI Projection (7,043 customers)

```
High-risk customers    :  1,521
Medium-risk customers  :    615
───────────────────────────────
Customers targeted     :  2,136
Expected retained @ 20%:    304

Revenue saved          :  $152,000
Campaign cost          :  $106,800
Net ROI                :   $45,200  (+42%)
```

---

## ⚙️ MLOps Pipeline

The `daily_pipeline.py` module simulates production deployment:

```bash
# Score one day of new customers
python -m src.daily_pipeline

# Simulate 30 days with drift monitoring
python -m src.daily_pipeline --days 30 --drift

# Score from an external file
python -m src.daily_pipeline --file /path/to/new_customers.csv
```

**Drift detection:** flags if the daily high-risk rate deviates >10pp from the training baseline — prompting model retraining.

---

## 📈 Feature Engineering

| Feature                       | Business Meaning                                              |
|-------------------------------|---------------------------------------------------------------|
| `avg_monthly_spend_per_tenure`| High spend early in lifecycle = price shock risk              |
| `charge_to_total_ratio`       | Recent spike in charges vs. historical total                  |
| `num_services`                | Bundle depth — more services = stickier customer              |
| `has_no_protection`           | No security/device protection = service gap risk              |
| `month_to_month_flag`         | Strongest single churn predictor                              |
| `electronic_check_flag`       | Payment method correlated with disengagement                  |
| `fiber_internet`              | High charges + high churn rate in fiber segment               |
| `is_long_tenure`              | >24 months → established customer, lower risk                 |

---

## 🖥️ Dashboard Features

- **KPI Banner** — Churn rate, high-risk count, estimated retained, projected ROI
- **Risk Donut** — Segment distribution (High/Medium/Low)
- **Churn Drivers** — Top 12 feature importances with business labels
- **Customer Risk Table** — Sortable, filterable, CSV export
- **What-If Simulator** — Adjust CLV, campaign cost, and retention rate interactively
- **Pipeline Health** — 30-day trend charts + run log

---

## 🛠️ Tech Stack

| Layer          | Tool                                     |
|----------------|------------------------------------------|
| Data           | pandas, numpy, synthetic generator       |
| ML             | scikit-learn (LogReg, RF, GradBoost)     |
| Serialisation  | joblib                                   |
| Visualisation  | matplotlib, seaborn                      |
| Dashboard      | Streamlit                                |
| Deployment     | Streamlit Cloud / Docker / Airflow-ready |

---

## 📝 Resume-Ready Highlights

- Built end-to-end churn prediction pipeline on 7,000+ customer records achieving **PR-AUC 0.953** and **92.8% recall** while maintaining >79% precision.
- Engineered 8 domain-specific features (spend/tenure ratios, bundle depth, payment flags) that improved model performance by ~12% over raw features alone.
- Designed business-centric threshold optimisation to balance recall ≥ 70% (catch churners) with precision ≥ 60% (cost-effective campaigns).
- Quantified $45,200 net ROI from targeted retention campaigns on a 7,000-customer base — a 42% return on $106,800 campaign spend.
- Implemented MLOps-ready daily batch scoring pipeline with model drift detection, idempotent run logging, and hot-swap model deployment.

---

## 📄 License

MIT — free to use, adapt, and include in portfolios.
