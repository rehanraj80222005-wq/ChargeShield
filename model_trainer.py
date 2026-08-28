"""
Model Training & Financial Cost-Matrix Threshold Optimizer
Trains the Dispute Viability Classifier and finds the optimal decision threshold
that maximizes net financial recovery and minimizes False-Positive costs.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

FEATURE_NUMERICAL = [
    "order_amount",
    "ip_billing_distance_km",
    "days_since_delivery",
    "customer_prior_orders",
    "customer_prior_disputes",
    "customer_prior_refunds"
]

FEATURE_CATEGORICAL = [
    "reason_code",
    "product_category",
    "card_brand"
]

FEATURE_BINARY = [
    "cvv_match",
    "avs_match",
    "three_ds_authenticated",
    "device_fingerprint_match",
    "carrier_delivered",
    "delivery_signature_present",
    "gps_match",
    "access_logs_confirmed",
    "support_ticket_opened",
    "tos_accepted"
]

ALL_FEATURES = FEATURE_NUMERICAL + FEATURE_CATEGORICAL + FEATURE_BINARY
TARGET = "ground_truth_winnable"

def build_preprocessing_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_NUMERICAL),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURE_CATEGORICAL),
            ("bin", "passthrough", FEATURE_BINARY)
        ]
    )
    return preprocessor

def calculate_financial_cost_matrix(y_true, y_prob, amounts, dispute_fees, threshold, labor_friction_cost=10.0):
    """
    Computes total merchant net financial outcome given a decision threshold.
    
    Outcomes:
    - True Positive (TP): Disputed & Won => +Amount - Dispute Fee
    - False Positive (FP): Disputed & Lost => -Dispute Fee - Labor Friction Cost
    - False Negative (FN): Accepted winnable claim => -Amount
    - True Negative (TN): Accepted legitimate loss => Avoided dispute fee
    """
    y_pred = (y_prob >= threshold).astype(int)
    
    tp_mask = (y_pred == 1) & (y_true == 1)
    fp_mask = (y_pred == 1) & (y_true == 0)
    fn_mask = (y_pred == 0) & (y_true == 1)
    tn_mask = (y_pred == 0) & (y_true == 0)

    tp_recovery = np.sum(amounts[tp_mask] - dispute_fees[tp_mask])
    fp_loss = np.sum(dispute_fees[fp_mask] + labor_friction_cost)
    fn_lost_opportunity = np.sum(amounts[fn_mask])

    net_recovery = tp_recovery - fp_loss - fn_lost_opportunity

    return {
        "threshold": threshold,
        "net_recovery": net_recovery,
        "tp_count": int(np.sum(tp_mask)),
        "fp_count": int(np.sum(fp_mask)),
        "fn_count": int(np.sum(fn_mask)),
        "tn_count": int(np.sum(tn_mask)),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }

def find_optimal_threshold(y_true, y_prob, amounts, dispute_fees):
    thresholds = np.linspace(0.10, 0.90, 81)
    best_threshold = 0.50
    best_net_recovery = -float("inf")
    metrics_history = []

    for t in thresholds:
        res = calculate_financial_cost_matrix(y_true, y_prob, amounts, dispute_fees, t)
        metrics_history.append(res)
        if res["net_recovery"] > best_net_recovery:
            best_net_recovery = res["net_recovery"]
            best_threshold = t

    return best_threshold, pd.DataFrame(metrics_history)

def train_chargeback_model(data_dir="data", model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET].values

    X_val = val_df[ALL_FEATURES]
    y_val = val_df[TARGET].values
    val_amounts = val_df["order_amount"].values
    val_fees = val_df["dispute_fee"].values

    # Build and fit pipeline
    preprocessor = build_preprocessing_pipeline()
    classifier = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_depth=6,
        random_state=42
    )

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    print("Training Dispute Viability Model...")
    model_pipeline.fit(X_train, y_train)

    # Predict probabilities on validation set
    val_probs = model_pipeline.predict_proba(X_val)[:, 1]

    # Find cost-optimal threshold
    optimal_tau, threshold_curve = find_optimal_threshold(y_val, val_probs, val_amounts, val_fees)
    
    val_roc_auc = roc_auc_score(y_val, val_probs)
    val_pr_auc = average_precision_score(y_val, val_probs)

    print(f"\n--- Validation Results ---")
    print(f"ROC-AUC: {val_roc_auc:.4f} | PR-AUC: {val_pr_auc:.4f}")
    print(f"Cost-Optimal Decision Threshold: tau* = {optimal_tau:.3f}")

    best_metrics = calculate_financial_cost_matrix(y_val, val_probs, val_amounts, val_fees, optimal_tau)
    print(f"Precision at tau*: {best_metrics['precision'] * 100:.2f}%")
    print(f"Recall at tau*:    {best_metrics['recall'] * 100:.2f}%")
    print(f"Validation Net Financial Recovery: ${best_metrics['net_recovery']:,.2f}")

    # Save artifacts
    artifacts = {
        "pipeline": model_pipeline,
        "optimal_threshold": optimal_tau,
        "features": ALL_FEATURES,
        "feature_numerical": FEATURE_NUMERICAL,
        "feature_categorical": FEATURE_CATEGORICAL,
        "feature_binary": FEATURE_BINARY,
        "threshold_curve": threshold_curve,
        "val_metrics": best_metrics
    }

    model_path = os.path.join(model_dir, "chargeback_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(artifacts, f)

    print(f"\nModel pipeline and threshold artifacts saved to '{model_path}'")
    return artifacts

if __name__ == "__main__":
    from data_generator import save_datasets
    if not os.path.exists("data/train.csv"):
        save_datasets("data")
    train_chargeback_model()
