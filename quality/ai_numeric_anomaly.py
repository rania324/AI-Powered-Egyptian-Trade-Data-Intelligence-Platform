
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table

OUTPUT_FILE = PROJECT_ROOT / "ai_numeric_anomaly_report.xlsx"

CONTAMINATION = 0.05
MIN_GROUP_SIZE = 20
RANDOM_STATE = 42


# =========================================================
# GENERAL HELPERS
# =========================================================

def safe_numeric(df, columns):

    result = df.copy()

    for col in columns:
        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )

    return result


def add_anomaly_model(
    df,
    feature_columns,
    record_id_column,
    record_type,
    group_column=None
):
    """
    Train Isolation Forest separately for each group.
    Grouping is used for currency-sensitive analysis.
    """

    outputs = []

    if df.empty:
        return pd.DataFrame()

    if group_column and group_column in df.columns:

        groups = df.groupby(
            group_column,
            dropna=False
        )

    else:

        groups = [("All Records", df)]

    for group_name, group in groups:

        group = group.copy()

        usable = group[
            feature_columns
        ].replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Rows with no usable numerical features
        valid_mask = usable.notna().any(axis=1)

        group = group.loc[valid_mask].copy()
        usable = usable.loc[valid_mask].copy()

        if group.empty:
            continue

        # Fill remaining missing feature values with
        # the median within the same group.
        usable = usable.fillna(
            usable.median()
        )

        usable = usable.fillna(0)

        result = group[
            [record_id_column]
        ].copy()

        result = result.rename(
            columns={
                record_id_column: "record_id"
            }
        )

        result["record_type"] = record_type
        result["analysis_group"] = str(group_name)

        for col in feature_columns:
            result[col] = group[col].values

        if len(group) < MIN_GROUP_SIZE:

            result["anomaly_label"] = 0
            result["anomaly_score"] = np.nan
            result["anomaly_status"] = "Not Evaluated - Small Group"

            outputs.append(result)
            continue

        # Log transform non-negative skewed financial
        # and quantity features.
        model_features = usable.copy()

        for col in model_features.columns:

            values = model_features[col]

            if (values >= 0).all():

                model_features[col] = np.log1p(values)

        scaler = StandardScaler()

        scaled = scaler.fit_transform(
            model_features
        )

        model = IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE
        )

        predictions = model.fit_predict(scaled)

        decision_scores = model.decision_function(
            scaled
        )

        result["anomaly_label"] = predictions

        # Higher score = more unusual
        result["anomaly_score"] = np.round(
            -decision_scores,
            6
        )

        result["anomaly_status"] = np.where(
            predictions == -1,
            "Suspicious - AI Review",
            "Normal Pattern"
        )

        outputs.append(result)

    if not outputs:
        return pd.DataFrame()

    return pd.concat(
        outputs,
        ignore_index=True
    )


# =========================================================
# 1. SHIPMENT ANOMALY DETECTION
# =========================================================

def analyze_shipments():

    print("\nAnalyzing shipment numerical data...")

    df = load_table("shipments").copy()

    numeric_columns = [
        "quantity",
        "unit_price_usd",
        "weight_kg"
    ]

    df = safe_numeric(
        df,
        numeric_columns
    )

    # Derived feature
    df["estimated_value_usd"] = (
        df["quantity"] * df["unit_price_usd"]
    )

    # Derived feature: weight per unit
    df["weight_per_unit"] = np.where(
        df["quantity"] > 0,
        df["weight_kg"] / df["quantity"],
        np.nan
    )

    features = [
        "quantity",
        "unit_price_usd",
        "weight_kg",
        "estimated_value_usd",
        "weight_per_unit"
    ]

    result = add_anomaly_model(
        df=df,
        feature_columns=features,
        record_id_column="id",
        record_type="Shipment"
    )

    return result


# =========================================================
# 2. INVOICE ANOMALY DETECTION
# =========================================================

def analyze_invoices():

    print("\nAnalyzing invoice numerical data...")

    df = load_table("invoices").copy()

    numeric_columns = [
        "amount",
        "tax_amount",
        "total_amount"
    ]

    df = safe_numeric(
        df,
        numeric_columns
    )

    # Derived feature: tax ratio
    df["tax_ratio"] = np.where(
        df["amount"] > 0,
        df["tax_amount"] / df["amount"],
        np.nan
    )

    # Derived feature: total / base amount
    df["total_to_amount_ratio"] = np.where(
        df["amount"] > 0,
        df["total_amount"] / df["amount"],
        np.nan
    )

    features = [
        "amount",
        "tax_amount",
        "total_amount",
        "tax_ratio",
        "total_to_amount_ratio"
    ]

    if "currency" not in df.columns:
        raise ValueError(
            "Currency column is required in invoices."
        )

    df["currency"] = (
        df["currency"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    result = add_anomaly_model(
        df=df,
        feature_columns=features,
        record_id_column="id",
        record_type="Invoice",
        group_column="currency"
    )

    return result


# =========================================================
# 3. PAYMENT ANOMALY DETECTION
# =========================================================

def analyze_payments():

    print("\nAnalyzing payment numerical data...")

    payments = load_table("payments").copy()
    invoices = load_table("invoices").copy()

    payments = safe_numeric(
        payments,
        ["amount"]
    )

    invoices = safe_numeric(
        invoices,
        ["amount", "tax_amount", "total_amount"]
    )

    # Get currency from the linked invoice.
    invoice_currency = invoices[
        ["id", "currency"]
    ].rename(
        columns={
            "id": "invoice_id",
            "currency": "invoice_currency"
        }
    )

    df = payments.merge(
        invoice_currency,
        on="invoice_id",
        how="left"
    )

    df["invoice_currency"] = (
        df["invoice_currency"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Additional feature: amount relative to invoice amount.
    invoice_amounts = invoices[
        ["id", "amount"]
    ].rename(
        columns={
            "id": "invoice_id",
            "amount": "invoice_amount"
        }
    )

    df = df.merge(
        invoice_amounts,
        on="invoice_id",
        how="left"
    )

    df["payment_to_invoice_ratio"] = np.where(
        df["invoice_amount"] > 0,
        df["amount"] / df["invoice_amount"],
        np.nan
    )

    features = [
        "amount",
        "payment_to_invoice_ratio"
    ]

    result = add_anomaly_model(
        df=df,
        feature_columns=features,
        record_id_column="id",
        record_type="Payment",
        group_column="invoice_currency"
    )

    return result


# =========================================================
# 4. COMBINE RESULTS
# =========================================================

def combine_results(
    shipment_results,
    invoice_results,
    payment_results
):

    frames = [
        shipment_results,
        invoice_results,
        payment_results
    ]

    frames = [
        frame for frame in frames
        if frame is not None and not frame.empty
    ]

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )


# =========================================================
# 5. SUMMARY
# =========================================================

def create_summary(results):

    columns = [
        "record_type",
        "analysis_group",
        "total_records",
        "anomaly_records",
        "anomaly_percentage"
    ]

    if results.empty:
        return pd.DataFrame(columns=columns)

    summary = (
        results.groupby(
            ["record_type", "analysis_group"],
            dropna=False
        )
        .agg(
            total_records=("record_id", "count"),
            anomaly_records=(
                "anomaly_label",
                lambda x: int((x == -1).sum())
            )
        )
        .reset_index()
    )

    summary["anomaly_percentage"] = (
        summary["anomaly_records"]
        / summary["total_records"]
        * 100
    ).round(2)

    return summary


# =========================================================
# 6. EXPORT
# =========================================================

def export_report(
    shipment_results,
    invoice_results,
    payment_results,
    all_results,
    summary
):

    print("\nExporting numerical AI report...")

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        shipment_results.to_excel(
            writer,
            sheet_name="Shipment Anomalies",
            index=False
        )

        invoice_results.to_excel(
            writer,
            sheet_name="Invoice Anomalies",
            index=False
        )

        payment_results.to_excel(
            writer,
            sheet_name="Payment Anomalies",
            index=False
        )

        all_results.to_excel(
            writer,
            sheet_name="All AI Results",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="AI Summary",
            index=False
        )

    print("\nReport saved to:")
    print(OUTPUT_FILE)


# =========================================================
# 7. MAIN
# =========================================================

def main():

    print("=" * 75)
    print("EGYPT TRADE - NUMERICAL AI ANOMALY DETECTION")
    print("=" * 75)

    shipment_results = analyze_shipments()

    invoice_results = analyze_invoices()

    payment_results = analyze_payments()

    all_results = combine_results(
        shipment_results,
        invoice_results,
        payment_results
    )

    summary = create_summary(
        all_results
    )

    export_report(
        shipment_results,
        invoice_results,
        payment_results,
        all_results,
        summary
    )

    print("\n" + "=" * 75)
    print("NUMERICAL AI RESULTS")
    print("=" * 75)

    print(
        summary.to_string(index=False)
    )

    print("\nTotal analyzed records:", len(all_results))

    if not all_results.empty:

        anomaly_count = int(
            (all_results["anomaly_label"] == -1).sum()
        )

        print(
            "Total AI anomaly flags:",
            anomaly_count
        )

    print("\nOriginal MySQL database was NOT modified.")

    print("=" * 75)


if __name__ == "__main__":
    main()
