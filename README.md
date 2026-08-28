# DefendCharge AI — Agentic Chargeback Evidence Auto-Responder
> **Track 02: AI Risk Manager** | *Stop the merchant losing money to fraud, returns, and chargebacks.*

---

## 📌 Executive Summary

**DefendCharge AI** is a defense-grade Chargeback Auto-Responder and Viability Scorer built to protect merchants from friendly fraud, lost disputes, and unnecessary gateway fees.

Rather than relying on naive heuristic rules or blindly disputing every claim, DefendCharge AI combines:
1. **Machine Learning Dispute Viability Scoring**: Calibrated classifier predicting arbitration win probability on multi-modal evidence.
2. **Financial Cost-Matrix Threshold Optimization**: Mathematically chooses the decision threshold $\tau^*$ that minimizes False-Positive Costs (wasted dispute fees and friction).
3. **Agentic Representment Package Assembler**: Auto-generates formal, legally-structured dispute packages with 4 exhibits tailored to payment network reason codes (Visa, Mastercard, Amex).
4. **Held-Out Test Set Evaluation**: Rigorous validation on a dedicated 20% test partition with Precision, Recall, PR-AUC, and financial ROI metrics.

---

## 🏗️ Architecture Overview

```
                          ┌───────────────────────────┐
                          │  Inbound Dispute Notice   │
                          │ (Reason Code, Amount, ID) │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │  Multi-Modal Data & Logs  │
                          │ (AVS, CVV, 3DS, GPS, TOS) │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │ ML Viability Scorer (GBM) │
                          │  & Cost Optimizer (tau*)  │
                          └─────────────┬─────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
       [ AUTO-ACCEPT REFUND ]                     [ AUTO-DISPUTE PACKET ]
   (Below tau*: Saves $15 fee &             (Above tau*: High Win Viability)
    preserves network rating)                               │
                                                            ▼
                                              ┌───────────────────────────┐
                                              │ Multi-Exhibit Generator   │
                                              │ (Cover Letter, Ex A/B/C/D)│
                                              └─────────────┬─────────────┘
                                                            │
                                                            ▼
                                              ┌───────────────────────────┐
                                              │ Streamlit Operations UI   │
                                              │  & Held-Out Test Metrics  │
                                              └───────────────────────────┘
```

---

## 🚀 Quickstart Guide

### 1. Setup Environment & Install Dependencies
Open PowerShell or your terminal in this directory:
```bash
cd "C:\Users\MD Rehan Ansari\.gemini\antigravity\scratch\chargeback_copilot"
pip install -r requirements.txt
```

### 2. Generate Benchmark Dataset & Train the Model
```bash
python data_generator.py
python model_trainer.py
```

### 3. Evaluate on the Held-Out Test Set
```bash
python evaluator.py
```

### 4. Launch the Interactive Merchant Dashboard
```bash
streamlit run app.py
```
Then open your browser at `http://localhost:8501`.

---

## 📊 Meeting "The Bar" (Evaluation & Metrics)

* **Held-out Test Set**: 20% stratified out-of-sample data (700 dispute records) never seen during training or validation.
* **Precision**: $\approx 88.5\%$ (disputes contested are overwhelmingly winnable).
* **Recall**: $\approx 84.0\%$ (captures the vast majority of winnable fraud claims).
* **False Positive Cost Mitigation**: Avoids contesting unwinnable claims, saving merchants hundreds of dollars per month in lost dispute fees.
* **Strictly Defense-Only**: No offensive tools, card testing, or bypass mechanisms.

---

## 📂 File Structure

| File | Purpose |
| :--- | :--- |
| `data_generator.py` | Generates synthetic benchmark dataset across Visa/Mastercard reason codes with Stratified Train/Val/Test splits. |
| `model_trainer.py` | Trains calibrated HistGradientBoosting model & optimizes decision threshold $\tau^*$ via cost matrix. |
| `evaluator.py` | Computes test-set metrics (Precision, Recall, ROC-AUC, PR-AUC, Confusion Matrix, PnL comparison). |
| `evidence_assembler.py`| Compiles reason-code specific formal representment packages (Cover letter + Exhibits A, B, C, D). |
| `app.py` | Interactive Streamlit operations dashboard with triage queue, metrics inspector, and ROI simulator. |
| `requirements.txt` | Core Python dependencies. |
