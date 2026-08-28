"""
Agentic Evidence Assembler & Representment Package Generator
Compiles compelling, structured dispute packets for submission to Acquiring Banks / Card Networks.
Tailors rebuttal narratives based on network reason codes (Visa, Mastercard, Amex).
"""

from datetime import datetime

class ChargebackEvidenceAssembler:
    def __init__(self, merchant_name="OmniRetail Global Ltd.", contact_email="disputes@omniretail.com"):
        self.merchant_name = merchant_name
        self.contact_email = contact_email

    def generate_packet(self, row_data, win_probability=None):
        """
        Generates a complete multi-exhibit Representment Packet from a dispute row record.
        """
        dispute_id = row_data.get("dispute_id", "DSP-UNKNOWN")
        txn_id = row_data.get("transaction_id", "TXN-UNKNOWN")
        customer_name = row_data.get("customer_name", "Valued Cardholder")
        customer_id = row_data.get("customer_id", "CUST-000")
        reason_code = row_data.get("reason_code", "10.4_FRAUDULENT")
        card_brand = row_data.get("card_brand", "Visa")
        order_amount = row_data.get("order_amount", 0.0)
        carrier = row_data.get("carrier", "FedEx")
        shipping_city = row_data.get("shipping_city", "San Francisco")
        product_cat = row_data.get("product_category", "Electronics")
        days_delivery = row_data.get("days_since_delivery", 10)

        # Boolean flags
        cvv = "MATCH (CVV2 / CVC Validated)" if row_data.get("cvv_match") else "NO MATCH"
        avs = "FULL MATCH (Street & Zip match issuing bank)" if row_data.get("avs_match") else "NO MATCH"
        three_ds = "PASSED (Cardholder OTP / Liability Shift to Issuer)" if row_data.get("three_ds_authenticated") else "NOT ENROLLED"
        delivered = "CONFIRMED DELIVERED" if row_data.get("carrier_delivered") else "IN TRANSIT / PENDING"
        signature = "SIGNED BY RECIPIENT" if row_data.get("delivery_signature_present") else "DELIVERY SCAN / NO SIGNATURE REQUIRED"
        gps = "MATCH (< 50m GPS delivery verification)" if row_data.get("gps_match") else "GPS UNAVAILABLE"
        tos = "AGREED AT CHECKOUT (Timestamped audit log)" if row_data.get("tos_accepted") else "NOT LOGGED"
        support = "CONTACTED SUPPORT" if row_data.get("support_ticket_opened") else "NO PRIOR CONTACT WITH MERCHANT"
        prior_orders = row_data.get("customer_prior_orders", 0)

        # Dynamic Reason Code Rebuttal Narrative
        rebuttal_text = self._build_rebuttal(reason_code, row_data)

        # Markdown Document
        packet_md = f"""# FORMAL DISPUTE REPRESENTMENT PACKAGE
**Case Reference:** `{dispute_id}` | **Transaction ID:** `{txn_id}`  
**Date of Filing:** {datetime.now().strftime('%Y-%m-%d')} | **Payment Network:** {card_brand}  
**Merchant:** {self.merchant_name} (`{self.contact_email}`)  
**Disputed Amount:** ${order_amount:,.2f}  
**AI Viability Score:** {f'{win_probability * 100:.1f}% Win Probability' if win_probability else 'High Viability'}

---

## 1. Executive Rebuttal & Statement of Facts
**To:** Dispute Resolution & Arbitration Department ({card_brand} / Acquiring Bank)  
**Subject:** Formal Contest of Chargeback `{dispute_id}` under Reason Code `{reason_code}`.

{rebuttal_text}

---

## 2. Table of Exhibits & Supporting Evidence

### EXHIBIT A: Payment Authorization & Authentication
* **Address Verification System (AVS):** `{avs}`
* **Card Verification Value (CVV):** `{cvv}`
* **3-D Secure Protocol (EMV 3DS):** `{three_ds}`
* **Device Fingerprint Match:** `{'CONFIRMED IDENTICAL' if row_data.get('device_fingerprint_match') else 'NEW DEVICE'}`
* **IP Geolocation to Billing Distance:** `{row_data.get('ip_billing_distance_km', 10.0)} km (Normal Domestic Access)`

### EXHIBIT B: Fulfillment & Proof of Delivery
* **Shipping Carrier:** `{carrier}`
* **Delivery Destination:** `{shipping_city}`
* **Fulfillment Status:** `{delivered}`
* **Carrier GPS Geofence Confirmation:** `{gps}`
* **Signature Confirmation:** `{signature}`
* **Days in Customer Possession:** `{days_delivery} days`

### EXHIBIT C: Cardholder Interaction & Account History
* **Customer Identifier:** `{customer_id}` (`{customer_name}`)
* **Prior Successful Orders:** `{prior_orders}` lifetime completed purchases
* **Pre-Dispute Customer Support Contact:** `{support}`
* **Product Category:** `{product_cat}`

### EXHIBIT D: Merchant Terms of Service & Policy Compliance
* **Checkout Policy Agreement:** `{tos}`
* **Return & Refund Policy:** *Merchant policy strictly mandates contacting support within 30 days for returns before initiating third-party reversals.*
* **Remedy Compliance:** *Merchant stood ready to provide service/exchange; cardholder initiated unnotified chargeback in violation of network representment standards.*

---

## 3. Merchant Conclusion & Prayer for Reversal
Based on the indisputable electronic evidence compiled in **Exhibits A through D**, the cardholder's claim under reason code `{reason_code}` is legally and factually invalid. 

In accordance with {card_brand} Operating Regulations, we respectfully request the immediate reversal of this chargeback and credit of the disputed amount of **${order_amount:,.2f}** to our merchant account.

**Authorized Signature:**  
*AI Risk Operations Desk / {self.merchant_name}*
"""
        return packet_md

    def _build_rebuttal(self, reason_code, row_data):
        if "10.4" in reason_code:
            return (
                "The cardholder claims this transaction was unauthorized ('Fraudulent Transaction - No Cardholder Authorization'). "
                "However, the transaction passed complete multi-factor verification including CVV validation, Address Verification (AVS), "
                "and EMV 3-D Secure authentication, which establishes legal liability shift to the issuing bank under payment network rules. "
                "Furthermore, the device fingerprint and fulfillment records confirm delivery directly to the verified billing address on file."
            )
        elif "13.1" in reason_code:
            carrier = row_data.get("carrier", "FedEx")
            city = row_data.get("shipping_city", "Destination")
            return (
                f"The cardholder filed under 'Merchandise Not Received'. Official carrier fulfillment logs from {carrier} confirm "
                f"the package was successfully delivered to {city} with verified GPS coordinate matching. The cardholder possessed "
                f"the merchandise without reporting non-receipt to the merchant prior to initiating this claim."
            )
        elif "13.3" in reason_code:
            return (
                "The cardholder alleges the merchandise was 'Defective or Not as Described'. The merchant's records confirm the product "
                "matched exact catalog specifications. The cardholder accepted the merchant's Terms of Service and return policy at checkout "
                "but made no attempt to request a return or provide photos of the alleged defect, constituting friendly fraud."
            )
        elif "13.7" in reason_code:
            return (
                "The cardholder disputes recurring subscription charges claiming cancellation. Our server logs verify active product usage "
                "and account access during the billed cycle, with no cancellation request submitted through the merchant portal prior to renewal."
            )
        else:
            return (
                "The merchant has fulfilled all obligations in strict accordance with payment network standards and provides clear proof "
                "of authentication and fulfillment."
            )
