"""
Held-Out Test Set Evaluator for Track 02: AI Risk Manager
Evaluates the Chargeback Auto-Responder on strictly isolated held-out test data.
Produces honest precision, recall, PR-AUC, ROC-AUC, and false-positive cost analysis.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report
)

def evaluate_held_out_test_set(data_path="data/test_held_out.csv", model_path="models/chargeback_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found. Run model_trainer.py first.")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Test data file '{data_path}' not found. Run data_generator.py first.")

    with open(model_path, "rb") as f:
        model_artifacts = pickle.load(f)

    pipeline = model_artifacts["pipeline"]
    optimal_tau = model_artifacts["optimal_threshold"]
    feature_cols = model_artifacts["features"]

    test_df = pd.read_csv(data_path)
    X_test = test_df[feature_cols]
    y_test = test_df["ground_truth_winnable"].values
    amounts = test_df["order_amount"].values
    fees = test_df["dispute_fee"].values

    # Predict probabilities
    y_probs = pipeline.predict_proba(X_test)[:, 1]
    
    # Decisions at optimal threshold vs naive 0.5 vs dispute all
    y_pred_opt = (y_probs >= optimal_tau).astype(int)
    y_pred_naive = (y_probs >= 0.50).astype(int)
    y_pred_all = np.ones_like(y_test)
    y_pred_none = np.zeros_like(y_test)

    # 1. Standard Metrics
    precision = precision_score(y_test, y_pred_opt)
    recall = recall_score(y_test, y_pred_opt)
    f1 = f1_score(y_test, y_pred_opt)
    roc_auc = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)
    cm = confusion_matrix(y_test, y_pred_opt)

    tn, fp, fn, tp = cm.ravel()

    # 2. Financial Strategy Comparisons
    def compute_strategy_pnl(preds, name):
        tp_m = (preds == 1) & (y_test == 1)
        fp_m = (preds == 1) & (y_test == 0)
        fn_m = (preds == 0) & (y_test == 1)
        tn_m = (preds == 0) & (y_test == 0)

        won_revenue = np.sum(amounts[tp_m] - fees[tp_m])
        fp_dispute_loss = np.sum(fees[fp_m] + 10.0) # $10 labor friction per lost case
        fn_missed_rev = np.sum(amounts[fn_m])
        net_pnl = won_revenue - fp_dispute_loss - fn_missed_rev

        return {
            "Strategy": name,
            "Total Disputed": int(np.sum(preds)),
            "Won Cases (TP)": int(np.sum(tp_m)),
            "Lost Disputes (FP)": int(np.sum(fp_m)),
            "Surrendered Winnable (FN)": int(np.sum(fn_m)),
            "Accepted Legitimate (TN)": int(np.sum(tn_m)),
            "Recovered Dollars": won_revenue,
            "False-Positive Loss": fp_dispute_loss,
            "Net Financial Return": net_pnl
        }

    opt_pnl = compute_strategy_pnl(y_pred_opt, f"AI Auto-Responder (Optimal tau={optimal_tau:.2f})")
    naive_pnl = compute_strategy_pnl(y_pred_naive, "Naive Model (tau=0.50)")
    all_pnl = compute_strategy_pnl(y_pred_all, "Dispute All Claims (Blind Representment)")
    none_pnl = compute_strategy_pnl(y_pred_none, "Accept All Claims (No Representment)")

    comparison_df = pd.DataFrame([opt_pnl, naive_pnl, all_pnl, none_pnl])

    # 3. Breakdown by Reason Code
    breakdown_records = []
    test_df["y_prob"] = y_probs
    test_df["y_pred"] = y_pred_opt

    for reason, group in test_df.groupby("reason_code"):
        r_y = group["ground_truth_winnable"].values
        r_p = group["y_pred"].values
        r_prec = precision_score(r_y, r_p, zero_division=0)
        r_rec = recall_score(r_y, r_p, zero_division=0)
        breakdown_records.append({
            "Reason Code": reason,
            "Sample Count": len(group),
            "True Winnable": int(np.sum(r_y)),
            "Disputed": int(np.sum(r_p)),
            "Precision": f"{r_prec * 100:.1f}%",
            "Recall": f"{r_rec * 100:.1f}%"
        })
    breakdown_df = pd.DataFrame(breakdown_records)

    print("=" * 60)
    print("      HELD-OUT TEST SET EVALUATION REPORT (Track 02)      ")
    print("=" * 60)
    print(f"Total Test Samples:     {len(test_df)}")
    print(f"ROC-AUC:                {roc_auc:.4f}")
    print(f"PR-AUC:                 {pr_auc:.4f}")
    print(f"Precision:              {precision * 100:.2f}%")
    print(f"Recall:                 {recall * 100:.2f}%")
    print(f"F1-Score:               {f1 * 100:.2f}%")
    print("\n--- Confusion Matrix ---")
    print(f"True Positives (Winnable & Disputed):   {tp}  (Recovered Funds)")
    print(f"False Positives (Lost & Disputed):      {fp}  (Wasted Dispute Fees)")
    print(f"False Negatives (Winnable Surrendered): {fn}  (Missed Revenue)")
    print(f"True Negatives (Legitimate & Accepted): {tn}  (Saved Fees & Rating)")
    print("\n--- Financial ROI Strategy Comparison ---")
    print(comparison_df.to_string(index=False))
    print("\n--- Breakdown by Reason Code ---")
    print(breakdown_df.to_string(index=False))
    print("=" * 60)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "comparison_df": comparison_df,
        "breakdown_df": breakdown_df,
        "test_df": test_df
    }

if __name__ == "__main__":
    evaluate_held_out_test_set()
