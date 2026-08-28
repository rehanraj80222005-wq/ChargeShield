"""
Data Generator & Synthetic Benchmark for Chargeback Viability Engine
Generates realistic dispute scenarios across major payment networks (Visa, Mastercard, Amex)
with authentic cardholder behavior, delivery tracking, authentication signals, and true outcomes.
"""

import os
import random
import numpy as np
import pandas as pd

def generate_dispute_dataset(num_samples=3500, random_seed=42):
    np.random.seed(random_seed)
    random.seed(random_seed)

    reason_codes = [
        "10.4_FRAUDULENT",            # Visa/MC: No cardholder authorization
        "13.1_NOT_RECEIVED",          # Visa/MC: Merchandise not received
        "13.3_NOT_AS_DESCRIBED",      # Visa/MC: Defective / not as described
        "13.7_CANCELED_RECURRING"     # Visa/MC: Subscription canceled
    ]
    reason_weights = [0.45, 0.30, 0.15, 0.10]

    carriers = ["FedEx", "UPS", "DHL", "BlueDart", "USPS"]
    card_brands = ["Visa", "Mastercard", "Amex", "RuPay"]
    product_categories = ["Electronics", "Apparel", "Digital Goods / SaaS", "Luxury Goods", "Home Goods"]

    records = []

    for i in range(num_samples):
        dispute_id = f"DSP-2026-{10000 + i}"
        txn_id = f"TXN-88{10000 + i}"
        customer_id = f"CUST-{random.randint(100, 999)}"
        
        reason = np.random.choice(reason_codes, p=reason_weights)
        card_brand = random.choice(card_brands)
        category = random.choice(product_categories)
        carrier = random.choice(carriers)

        # Order financial values
        if category in ["Electronics", "Luxury Goods"]:
            order_amount = round(np.random.uniform(150.0, 850.0), 2)
        elif category == "Digital Goods / SaaS":
            order_amount = round(np.random.uniform(20.0, 199.0), 2)
        else:
            order_amount = round(np.random.uniform(35.0, 280.0), 2)

        dispute_fee = 15.00  # Standard gateway chargeback fee

        # Customer historical behavior
        customer_prior_orders = int(np.random.exponential(scale=3.5))
        customer_prior_disputes = np.random.choice([0, 1, 2, 3], p=[0.75, 0.18, 0.05, 0.02])
        customer_prior_refunds = np.random.choice([0, 1, 2, 3], p=[0.70, 0.20, 0.07, 0.03])

        # Security & Authentication Signals
        cvv_match = np.random.choice([1, 0], p=[0.92, 0.08])
        avs_match = np.random.choice([1, 0], p=[0.85, 0.15])
        three_ds_authenticated = np.random.choice([1, 0], p=[0.60, 0.40])
        device_fingerprint_match = np.random.choice([1, 0], p=[0.88, 0.12])
        ip_billing_distance_km = round(np.random.exponential(scale=45.0), 1)

        # Delivery & Fulfillment Signals
        if category == "Digital Goods / SaaS":
            carrier_delivered = 1
            delivery_signature_present = 0
            gps_match = 1
            access_logs_confirmed = np.random.choice([1, 0], p=[0.85, 0.15])
        else:
            carrier_delivered = np.random.choice([1, 0], p=[0.89, 0.11])
            delivery_signature_present = np.random.choice([1, 0], p=[0.45, 0.55]) if carrier_delivered else 0
            gps_match = np.random.choice([1, 0], p=[0.82, 0.18]) if carrier_delivered else 0
            access_logs_confirmed = 0

        # Customer interaction
        support_ticket_opened = np.random.choice([1, 0], p=[0.35, 0.65])
        tos_accepted = np.random.choice([1, 0], p=[0.96, 0.04])
        days_since_delivery = random.randint(2, 75)

        # Ground Truth Outcome Logic (Defense Viability / Win Determination)
        # Represents realistic banking dispute arbitration guidelines
        win_score = 0.0

        if reason == "10.4_FRAUDULENT":
            # Card network rules shift liability to issuer if 3DS was passed or CVV+AVS+Device matched
            if three_ds_authenticated:
                win_score += 0.55
            if cvv_match and avs_match:
                win_score += 0.25
            if device_fingerprint_match and ip_billing_distance_km < 50:
                win_score += 0.15
            if customer_prior_orders > 2:
                win_score += 0.15

        elif reason == "13.1_NOT_RECEIVED":
            # Win requires proof of delivery to the matching billing address
            if carrier_delivered and gps_match:
                win_score += 0.45
            if delivery_signature_present:
                win_score += 0.35
            if access_logs_confirmed and category == "Digital Goods / SaaS":
                win_score += 0.60
            if days_since_delivery > 60:
                win_score += 0.15  # Beyond allowable dispute window

        elif reason == "13.3_NOT_AS_DESCRIBED":
            # Win requires proof that customer agreed to specs or never requested return via policy
            if tos_accepted:
                win_score += 0.30
            if not support_ticket_opened:
                win_score += 0.35  # Friendly fraud: didn't contact merchant first
            if customer_prior_refunds > 2:
                win_score += 0.20  # Serial refund abuser
            if carrier_delivered:
                win_score += 0.15

        elif reason == "13.7_CANCELED_RECURRING":
            if tos_accepted and access_logs_confirmed:
                win_score += 0.50
            if not support_ticket_opened:
                win_score += 0.30
            if days_since_delivery < 15:
                win_score += 0.20

        # Account penalty if prior dispute history is high (frequent abuser easier to prove)
        if customer_prior_disputes >= 2:
            win_score += 0.10

        # Add slight realistic noise to simulate subjective bank arbitration
        win_prob = 1 / (1 + np.exp(-(win_score - 0.55) * 5.0))
        true_winnable = 1 if (np.random.rand() < win_prob) else 0

        # Customer details for documentation
        customer_name = f"Customer_{customer_id}"
        shipping_city = random.choice(["Bengaluru", "Mumbai", "Delhi", "San Francisco", "Austin", "London", "Toronto"])

        records.append({
            "dispute_id": dispute_id,
            "transaction_id": txn_id,
            "customer_id": customer_id,
            "customer_name": customer_name,
            "card_brand": card_brand,
            "product_category": category,
            "carrier": carrier,
            "shipping_city": shipping_city,
            "order_amount": order_amount,
            "dispute_fee": dispute_fee,
            "reason_code": reason,
            "cvv_match": cvv_match,
            "avs_match": avs_match,
            "three_ds_authenticated": three_ds_authenticated,
            "device_fingerprint_match": device_fingerprint_match,
            "ip_billing_distance_km": ip_billing_distance_km,
            "carrier_delivered": carrier_delivered,
            "delivery_signature_present": delivery_signature_present,
            "gps_match": gps_match,
            "access_logs_confirmed": access_logs_confirmed,
            "support_ticket_opened": support_ticket_opened,
            "tos_accepted": tos_accepted,
            "days_since_delivery": days_since_delivery,
            "customer_prior_orders": customer_prior_orders,
            "customer_prior_disputes": customer_prior_disputes,
            "customer_prior_refunds": customer_prior_refunds,
            "ground_truth_winnable": true_winnable
        })

    df = pd.DataFrame(records)

    # Stratified Train (70%), Val (10%), Held-out Test (20%)
    shuffled = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    n = len(shuffled)
    train_idx = int(0.70 * n)
    val_idx = int(0.80 * n)

    train_df = shuffled.iloc[:train_idx]
    val_df = shuffled.iloc[train_idx:val_idx]
    test_df = shuffled.iloc[val_idx:]

    return shuffled, train_df, val_df, test_df

def save_datasets(output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    full_df, train_df, val_df, test_df = generate_dispute_dataset()

    full_path = os.path.join(output_dir, "disputes_full.csv")
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test_held_out.csv")

    full_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Generated {len(full_df)} dispute records.")
    print(f"Train set: {len(train_df)} | Val set: {len(val_df)} | Held-out Test set: {len(test_df)}")
    print(f"Dataset saved successfully in '{output_dir}/'")

if __name__ == "__main__":
    save_datasets()
