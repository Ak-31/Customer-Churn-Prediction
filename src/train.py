"""
src/train.py
────────────
Trains three models on the Telco churn dataset:
  1. Logistic Regression   — interpretable baseline
  2. Random Forest         — handles non-linearity, robust to outliers
  3. Gradient Boosting     — high-performance sequential ensemble (XGBoost proxy)

Business metric strategy
─────────────────────────
  False Negative (miss a churner)  = lost CLV ($500)  -> HIGH cost
  False Positive (bother loyal)    = wasted campaign ($50) -> LOW cost
  -> Optimise for recall >= 70% while keeping precision >= 60%.
  -> Use PR-AUC as the primary ranking metric during CV.

Class imbalance handling
─────────────────────────
  class_weight='balanced' is used instead of SMOTE because:
  - No extra synthetic samples inflating training set size.
  - Works directly with sklearn Pipeline.
  - Achieves comparable recall on this dataset (documented in results).
"""

import numpy as np
import pandas as pd
import joblib
import json
import warnings
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline       import Pipeline
from sklearn.model_selection import (StratifiedKFold, RandomizedSearchCV,
                                     train_test_split)
from sklearn.metrics        import (
    precision_recall_curve, average_precision_score,
    recall_score, precision_score, f1_score,
    roc_auc_score, classification_report
)

from src.preprocessing import build_preprocessor, prepare_X_y, save_preprocessor
from config import (MODEL_DIR, RANDOM_STATE, TEST_SIZE, VAL_SIZE,
                    TARGET_RECALL, MIN_PRECISION)

warnings.filterwarnings("ignore")


# ── Model catalogue ────────────────────────────────────────────────────────
def _get_model_catalogue():
    """Returns {name: (estimator, param_grid)} for RandomizedSearchCV."""
    return {
        "logistic_regression": (
            LogisticRegression(
                max_iter=1000, random_state=RANDOM_STATE,
                class_weight="balanced", solver="lbfgs"
            ),
            {
                "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "model__penalty": ["l2"],
            }
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE,
                class_weight="balanced", n_jobs=-1
            ),
            {
                "model__n_estimators":       [100, 200, 300],
                "model__max_depth":          [4, 6, 8, None],
                "model__min_samples_leaf":   [1, 5, 10],
                "model__max_features":       ["sqrt", "log2"],
            }
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(
                random_state=RANDOM_STATE, subsample=0.8
            ),
            {
                "model__n_estimators":     [100, 200, 300],
                "model__learning_rate":    [0.05, 0.1, 0.2],
                "model__max_depth":        [3, 4, 5],
                "model__min_samples_leaf": [5, 10, 20],
            }
        ),
    }


# ── Threshold optimiser ────────────────────────────────────────────────────
def find_optimal_threshold(model, X_val, y_val,
                            target_recall=TARGET_RECALL,
                            min_precision=MIN_PRECISION):
    """
    Walk the precision-recall curve to find the lowest threshold where
      recall  >= target_recall  AND  precision >= min_precision.
    Falls back to the threshold that maximises F1 if constraints can't be met.
    Returns (threshold, metrics_dict).
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)

    # Align arrays (sklearn returns len+1 for p/r)
    precisions = precisions[:-1]
    recalls    = recalls[:-1]

    mask = (recalls >= target_recall) & (precisions >= min_precision)
    if mask.any():
        f1s  = 2 * precisions[mask] * recalls[mask] / (precisions[mask] + recalls[mask] + 1e-9)
        thr  = float(thresholds[mask][np.argmax(f1s)])
    else:
        f1s  = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        thr  = float(thresholds[np.argmax(f1s)])

    y_pred = (y_prob >= thr).astype(int)
    metrics = {
        "threshold": round(thr, 4),
        "recall":    round(float(recall_score(y_val, y_pred)), 4),
        "precision": round(float(precision_score(y_val, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_val, y_pred)), 4),
        "roc_auc":   round(float(roc_auc_score(y_val, y_prob)), 4),
        "pr_auc":    round(float(average_precision_score(y_val, y_prob)), 4),
    }
    return thr, metrics


# ── Training entry point ───────────────────────────────────────────────────
def train_all_models(df):
    """
    Full training pipeline:
      1. Prepare features
      2. Split train / validation / test
      3. For each model: hyperparam search -> threshold tuning -> evaluation
      4. Save best model + preprocessor + metrics
    Returns dict of results for reporting.
    """
    print("\n" + "="*60)
    print("  CHURN PREDICTION -- MODEL TRAINING")
    print("="*60)

    X, y = prepare_X_y(df)
    print(f"\n[train] Dataset: {X.shape[0]:,} rows, {X.shape[1]} features")
    print(f"[train] Churn rate: {y.mean():.1%}")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"[train] Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    catalogue   = _get_model_catalogue()
    cv          = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_results = {}
    best_score  = -1
    best_name   = None

    for name, (estimator, param_grid) in catalogue.items():
        print(f"\n-- Training: {name} " + "-"*35)

        preprocessor = build_preprocessor()
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])

        search = RandomizedSearchCV(
            pipe, param_grid, n_iter=20,
            scoring="average_precision",
            cv=cv, n_jobs=-1,
            random_state=RANDOM_STATE, verbose=0
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_

        thr, val_metrics = find_optimal_threshold(best_pipe, X_val, y_val)
        print(f"  Val  PR-AUC={val_metrics['pr_auc']:.4f}  "
              f"Recall={val_metrics['recall']:.4f}  "
              f"Prec={val_metrics['precision']:.4f}  @thr={thr:.3f}")

        y_prob_test = best_pipe.predict_proba(X_test)[:, 1]
        y_pred_test = (y_prob_test >= thr).astype(int)
        test_metrics = {
            "threshold": thr,
            "recall":    round(float(recall_score(y_test, y_pred_test)), 4),
            "precision": round(float(precision_score(y_test, y_pred_test, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_test, y_pred_test)), 4),
            "roc_auc":   round(float(roc_auc_score(y_test, y_prob_test)), 4),
            "pr_auc":    round(float(average_precision_score(y_test, y_prob_test)), 4),
        }
        print(f"  Test PR-AUC={test_metrics['pr_auc']:.4f}  "
              f"Recall={test_metrics['recall']:.4f}  "
              f"Prec={test_metrics['precision']:.4f}")

        all_results[name] = {
            "pipeline":     best_pipe,
            "threshold":    thr,
            "val_metrics":  val_metrics,
            "test_metrics": test_metrics,
            "params":       search.best_params_,
        }

        if test_metrics["pr_auc"] > best_score:
            best_score = test_metrics["pr_auc"]
            best_name  = name

    # ── Save artefacts ─────────────────────────────────────────────────────
    print(f"\n[train] Best model: {best_name}  (PR-AUC={best_score:.4f})")

    best_pipeline = all_results[best_name]["pipeline"]
    joblib.dump(best_pipeline,                     MODEL_DIR / "best_model.pkl")
    joblib.dump(all_results[best_name]["threshold"], MODEL_DIR / "best_threshold.pkl")
    save_preprocessor(best_pipeline.named_steps["prep"])

    metrics_out = {
        name: {
            "val_metrics":  res["val_metrics"],
            "test_metrics": res["test_metrics"],
            "params":       {k: str(v) for k, v in res["params"].items()},
        }
        for name, res in all_results.items()
    }
    metrics_out["best_model"] = best_name

    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)

    _save_feature_importance(all_results)
    print(f"[train] Artefacts saved to {MODEL_DIR}")
    return all_results


def _save_feature_importance(all_results):
    feat_imp_all = {}
    for name in ["random_forest", "gradient_boosting"]:
        if name not in all_results:
            continue
        pipe = all_results[name]["pipeline"]
        prep = pipe.named_steps["prep"]
        mdl  = pipe.named_steps["model"]

        num_names = list(prep.transformers_[0][2])
        ohe_names = list(prep.named_transformers_["cat"]
                         .get_feature_names_out(prep.transformers_[1][2]))
        bin_names = list(prep.transformers_[2][2])
        feat_names = num_names + ohe_names + bin_names

        fi = pd.Series(mdl.feature_importances_, index=feat_names)
        feat_imp_all[name] = fi.sort_values(ascending=False).head(20).to_dict()

    with open(MODEL_DIR / "feature_importances.json", "w") as f:
        json.dump(feat_imp_all, f, indent=2)


if __name__ == "__main__":
    from config import HISTORICAL_DATA
    from src.data_generator import generate_telco_data

    if not HISTORICAL_DATA.exists():
        print("[train] Generating synthetic data first...")
        df = generate_telco_data()
        df.to_csv(HISTORICAL_DATA, index=False)
    else:
        df = pd.read_csv(HISTORICAL_DATA)

    train_all_models(df)
