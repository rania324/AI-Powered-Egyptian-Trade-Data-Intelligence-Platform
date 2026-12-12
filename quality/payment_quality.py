
import os
import sys
from datetime import datetime

import pandas as pd
from rapidfuzz import process, fuzz

# =========================================================
# Project Configuration
# =========================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database import load_table


OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "payment_quality_report.xlsx"
)

TOLERANCE = 0.02


# =========================================================
# Valid Values
# =========================================================

VALID_METHODS = [
    "تحويل بنكي",
    "خطاب اعتماد",
    "نقدا",
    "شيك",
    "كمبيالة",
]

VALID_STATUSES = [
    "مدفوعة",
    "مدفوعة جزئيا",
    "غير مدفوعة",
    "متأخرة",
]

VALID_BANKS = [
    "بنك القاهرة",
    "بنك الإسكندرية",
    "بنك فيصل الإسلامي",
    "البنك العربي الأفريقي",
    "بنك التعمير والإسكان",
    "البنك الأهلي المصري",
    "بنك مصر",
    "البنك التجاري الدولي",
]

CURRENCY_ALIASES = {
    "USD": "USD",
    "US$": "USD",
    "usd": "USD",
    "EGP": "EGP",
    "egp": "EGP",
    "EUR": "EUR",
    "eur": "EUR",
}


# =========================================================
# Utility Functions
# =========================================================

def suggest_value(value, choices, threshold=85):

    if pd.isna(value):
        return None, 0

    result = process.extractOne(
        str(value),
        choices,
        scorer=fuzz.ratio
    )

    if result is None:
        return None, 0

    suggestion, score, _ = result

    if score >= threshold and suggestion != value:
        return suggestion, round(score, 2)

    return None, round(score, 2)


def normalize_currency(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    return CURRENCY_ALIASES.get(
        value,
        value.upper()
    )


def add_issue(
    issues,
    record_id,
    issue_type,
    severity,
    description,
    recommendation="",
    record_type="Payment"
):

    issues.append({
        "record_id": record_id,
        "record_type": record_type,
        "issue_type": issue_type,
        "severity": severity,
        "description": description,
        "recommendation": recommendation
    })


# =========================================================
# Main Analysis
# =========================================================

def run_payment_quality():

    print("\nLoading payments and invoices...")

    payments = load_table("payments")
    invoices = load_table("invoices")

    required_payment_columns = [
        "id",
        "invoice_id",
        "payment_date",
        "amount",
        "method",
        "bank_name",
        "reference_no"
    ]

    required_invoice_columns = [
        "id",
        "invoice_no",
        "issue_date",
        "due_date",
        "currency",
        "total_amount",
        "status"
    ]

    # Validate required columns

    for col in required_payment_columns:

        if col not in payments.columns:

            raise ValueError(
                f"Missing payments column: {col}"
            )

    for col in required_invoice_columns:

        if col not in invoices.columns:

            raise ValueError(
                f"Missing invoices column: {col}"
            )

    payments = payments.copy()
    invoices = invoices.copy()

    issues = []

    # -----------------------------------------------------
    # 1. Missing Values
    # -----------------------------------------------------

    for col in required_payment_columns:

        missing_rows = payments[
            payments[col].isna()
        ]

        for _, row in missing_rows.iterrows():

            add_issue(
                issues,
                row["id"],
                "Missing Value",
                "High",
                f"Missing value in {col}",
                f"Review the {col} field",
                record_type="Payment"
            )

    # -----------------------------------------------------
    # 2. Date Validation
    # -----------------------------------------------------

    payments["payment_date_parsed"] = pd.to_datetime(
        payments["payment_date"],
        errors="coerce"
    )

    invoices["issue_date_parsed"] = pd.to_datetime(
        invoices["issue_date"],
        errors="coerce"
    )

    today = pd.Timestamp(
        datetime.now().date()
    )

    invalid_dates = payments[
        payments["payment_date_parsed"].isna()
    ]

    for _, row in invalid_dates.iterrows():

        add_issue(
            issues,
            row["id"],
            "Invalid Payment Date",
            "High",
            "Payment date cannot be parsed",
            "Review the payment date",
            record_type="Payment"
        )

    future_dates = payments[
        payments["payment_date_parsed"] > today
    ]

    for _, row in future_dates.iterrows():

        add_issue(
            issues,
            row["id"],
            "Future Payment Date",
            "Review",
            "Payment date is later than today",
            "Verify whether this is a scheduled payment",
            record_type="Payment"
        )

    # -----------------------------------------------------
    # 3. Negative and Zero Amounts
    # -----------------------------------------------------

    negative_payments = payments[
        payments["amount"] < 0
    ]

    for _, row in negative_payments.iterrows():

        add_issue(
            issues,
            row["id"],
            "Negative Payment",
            "Review",
            f"Negative payment amount: {row['amount']}",
            "Check whether this is a refund or reversal",
            record_type="Payment"
        )

    zero_payments = payments[
        payments["amount"] == 0
    ]

    for _, row in zero_payments.iterrows():

        add_issue(
            issues,
            row["id"],
            "Zero Payment",
            "Review",
            "Payment amount equals zero",
            "Verify the payment record",
            record_type="Payment"
        )

    # -----------------------------------------------------
    # 4. Foreign Key Validation
    # -----------------------------------------------------

    valid_invoice_ids = set(
        invoices["id"]
    )

    invalid_invoice_refs = payments[
        ~payments["invoice_id"].isin(valid_invoice_ids)
    ]

    for _, row in invalid_invoice_refs.iterrows():

        add_issue(
            issues,
            row["id"],
            "Invalid Invoice Reference",
            "High",
            f"Invoice ID {row['invoice_id']} does not exist",
            "Correct the invoice reference",
            record_type="Payment"
        )

    # -----------------------------------------------------
    # 5. Exact Duplicate Payments
    # Exclude primary key only
    # -----------------------------------------------------

    duplicate_columns = [
        col for col in payments.columns
        if col not in [
            "id",
            "payment_date_parsed"
        ]
    ]

    exact_mask = payments.duplicated(
        subset=duplicate_columns,
        keep=False
    )

    exact_duplicates = payments[
        exact_mask
    ].copy()

    exact_duplicate_groups = []

    if not exact_duplicates.empty:

        for signature, group in exact_duplicates.groupby(
            duplicate_columns,
            dropna=False
        ):

            exact_duplicate_groups.append({

                "payment_ids": ", ".join(
                    group["id"].astype(str)
                ),

                "invoice_id": group[
                    "invoice_id"
                ].iloc[0],

                "reference_no": group[
                    "reference_no"
                ].iloc[0],

                "amount": group[
                    "amount"
                ].iloc[0],

                "records_in_group": len(group),

                "extra_duplicate_records": len(group) - 1
            })

            for payment_id in group["id"]:

                add_issue(
                    issues,
                    payment_id,
                    "Exact Duplicate Payment",
                    "High",
                    "Payment is identical to another record except ID",
                    "Review duplicate records; do not delete automatically",
                    record_type="Payment"
                )

    exact_duplicate_groups = pd.DataFrame(
        exact_duplicate_groups
    )

    # -----------------------------------------------------
    # 6. Duplicate Reference Numbers
    # -----------------------------------------------------

    duplicate_reference_rows = payments[
        payments["reference_no"].notna()
        & payments["reference_no"].duplicated(
            keep=False
        )
    ].copy()

    reference_groups = []

    if not duplicate_reference_rows.empty:

        for reference, group in duplicate_reference_rows.groupby(
            "reference_no"
        ):

            reference_groups.append({

                "reference_no": reference,

                "payment_ids": ", ".join(
                    group["id"].astype(str)
                ),

                "invoice_ids": ", ".join(
                    group["invoice_id"].astype(str)
                ),

                "record_count": len(group),

                "distinct_invoices": group[
                    "invoice_id"
                ].nunique(),

                "distinct_amounts": group[
                    "amount"
                ].nunique(),

                "distinct_dates": group[
                    "payment_date"
                ].nunique(),

                "distinct_methods": group[
                    "method"
                ].nunique(),

                "distinct_banks": group[
                    "bank_name"
                ].nunique(),

                "review_required": True
            })

            for payment_id in group["id"]:

                add_issue(
                    issues,
                    payment_id,
                    "Duplicate Payment Reference",
                    "High",
                    f"Reference number {reference} is repeated",
                    "Verify whether the payment was recorded more than once",
                    record_type="Payment"
                )

    reference_report = pd.DataFrame(
        reference_groups
    )

    # -----------------------------------------------------
    # 7. Payment Method Spelling Suggestions
    # -----------------------------------------------------

    method_suggestions = []

    for method, count in payments[
        "method"
    ].value_counts(dropna=False).items():

        suggestion, score = suggest_value(
            method,
            VALID_METHODS,
            threshold=85
        )

        method_suggestions.append({

            "original_value": method,

            "suggested_value": suggestion,

            "similarity_percentage": score,

            "record_count": count,

            "classification": (
                "Suggested Correction"
                if suggestion
                else "Canonical / Manual Review"
            )
        })

    method_report = pd.DataFrame(
        method_suggestions
    )

    # -----------------------------------------------------
    # 8. Bank Name Spelling Suggestions
    # -----------------------------------------------------

    bank_suggestions = []

    for bank, count in payments[
        "bank_name"
    ].value_counts(dropna=False).items():

        suggestion, score = suggest_value(
            bank,
            VALID_BANKS,
            threshold=85
        )

        bank_suggestions.append({

            "original_value": bank,

            "suggested_value": suggestion,

            "similarity_percentage": score,

            "record_count": count,

            "classification": (
                "Suggested Correction"
                if suggestion
                else "Canonical / Manual Review"
            )
        })

    bank_report = pd.DataFrame(
        bank_suggestions
    )

    # -----------------------------------------------------
    # 9. Invoice Status Spelling Suggestions
    # -----------------------------------------------------

    status_suggestions = []

    for status, count in invoices[
        "status"
    ].value_counts(dropna=False).items():

        suggestion, score = suggest_value(
            status,
            VALID_STATUSES,
            threshold=85
        )

        status_suggestions.append({

            "original_value": status,

            "suggested_value": suggestion,

            "similarity_percentage": score,

            "record_count": count,

            "classification": (
                "Suggested Correction"
                if suggestion
                else "Canonical / Manual Review"
            )
        })

    status_report = pd.DataFrame(
        status_suggestions
    )

    # -----------------------------------------------------
    # 10. Prepare Payment Records for Reconciliation
    # -----------------------------------------------------

    # The payments table has no currency column.
    # We temporarily assume payment currency matches
    # the currency of its linked invoice.
    # This assumption must be verified.

    payment_currency = payments.merge(
        invoices[["id", "currency"]],
        left_on="invoice_id",
        right_on="id",
        how="left",
        suffixes=("", "_invoice")
    )

    payment_currency["normalized_currency"] = (
        payment_currency["currency"].apply(
            normalize_currency
        )
    )

    # Raw reconciliation: includes all payment records

    raw_totals = payment_currency.groupby(
        "invoice_id"
    ).agg(

        raw_payment_count=("id", "count"),

        raw_total_paid=("amount", "sum"),

        negative_payment_count=(
            "amount",
            lambda x: (x < 0).sum()
        )

    ).reset_index()

    # Adjusted reconciliation:
    # Exclude exact duplicate payment rows analytically only.
    # Original database records are never modified.

    deduplicated_payments = payment_currency.drop_duplicates(
        subset=duplicate_columns,
        keep="first"
    )

    adjusted_totals = deduplicated_payments.groupby(
        "invoice_id"
    ).agg(

        adjusted_payment_count=("id", "count"),

        adjusted_total_paid=("amount", "sum")

    ).reset_index()

    reconciliation = invoices[
        [
            "id",
            "invoice_no",
            "currency",
            "total_amount",
            "status"
        ]
    ].copy()

    reconciliation = reconciliation.merge(
        raw_totals,
        left_on="id",
        right_on="invoice_id",
        how="left"
    )

    reconciliation = reconciliation.merge(
        adjusted_totals,
        on="invoice_id",
        how="left"
    )

    numeric_columns = [
        "raw_payment_count",
        "raw_total_paid",
        "negative_payment_count",
        "adjusted_payment_count",
        "adjusted_total_paid"
    ]

    reconciliation[numeric_columns] = (
        reconciliation[numeric_columns].fillna(0)
    )

    reconciliation["raw_difference"] = (
        reconciliation["total_amount"]
        - reconciliation["raw_total_paid"]
    )

    reconciliation["adjusted_difference"] = (
        reconciliation["total_amount"]
        - reconciliation["adjusted_total_paid"]
    )

    reconciliation["currency_normalized"] = (
        reconciliation["currency"].apply(
            normalize_currency
        )
    )

    # -----------------------------------------------------
    # 11. Financial Reconciliation Findings
    # -----------------------------------------------------

    for _, row in reconciliation.iterrows():

        invoice_id = row["id"]

        if row["adjusted_total_paid"] > (
            row["total_amount"] + TOLERANCE
        ):

            add_issue(
                issues,
                invoice_id,
                "Potential Overpayment",
                "Review",
                (
                    f"Adjusted payments ({row['adjusted_total_paid']}) "
                    f"exceed invoice total ({row['total_amount']})"
                ),
                "Verify duplicate payments, refunds, and currency",
                record_type="Invoice"
            )

        if (
            row["adjusted_total_paid"]
            < row["total_amount"] - TOLERANCE
            and row["adjusted_total_paid"] > 0
        ):

            add_issue(
                issues,
                invoice_id,
                "Outstanding Invoice Balance",
                "Review",
                (
                    f"Remaining balance: "
                    f"{row['adjusted_difference']}"
                ),
                "Verify whether the invoice is partially paid",
                record_type="Invoice"
            )

    # -----------------------------------------------------
    # 12. Invoice Status vs Payment Amount
    # -----------------------------------------------------

    for _, row in reconciliation.iterrows():

        status = row["status"]

        paid = row["adjusted_total_paid"]

        total = row["total_amount"]

        count = row["adjusted_payment_count"]

        if status == "مدفوعة" and (
            paid < total - TOLERANCE
        ):

            add_issue(
                issues,
                row["id"],
                "Paid Status Inconsistency",
                "Review",
                "Invoice marked as paid but adjusted payments are below total",
                "Verify payment records and invoice status",
                record_type="Invoice"
            )

        elif status == "غير مدفوعة" and (
            paid > TOLERANCE
        ):

            add_issue(
                issues,
                row["id"],
                "Unpaid Status Inconsistency",
                "Review",
                "Invoice marked as unpaid but payment records exist",
                "Verify invoice status",
                record_type="Invoice"
            )

        elif status == "مدفوعة جزئيا" and (
            count == 0 or paid <= TOLERANCE
        ):

            add_issue(
                issues,
                row["id"],
                "Partial Payment Status Inconsistency",
                "Review",
                "Invoice marked partially paid but no positive payment balance exists",
                "Verify payment records and invoice status",
                record_type="Invoice"
            )

        elif status == "مدفوعة جزئيا" and (
            paid >= total - TOLERANCE
        ):

            add_issue(
                issues,
                row["id"],
                "Partial Payment Status Inconsistency",
                "Review",
                "Invoice marked partially paid but payments cover its total",
                "Verify invoice status",
                record_type="Invoice"
            )

    # -----------------------------------------------------
    # 13. Payment Before Invoice Issue Date
    # -----------------------------------------------------

    payment_invoice_dates = payments.merge(
        invoices[["id", "issue_date"]],
        left_on="invoice_id",
        right_on="id",
        how="inner",
        suffixes=("_payment", "_invoice")
    )

    payment_invoice_dates["issue_date_parsed"] = (
        pd.to_datetime(
            payment_invoice_dates["issue_date"],
            errors="coerce"
        )
    )

    payment_before_issue = payment_invoice_dates[
        payment_invoice_dates["payment_date_parsed"].notna()
        & payment_invoice_dates["issue_date_parsed"].notna()
        & (
            payment_invoice_dates["payment_date_parsed"]
            < payment_invoice_dates["issue_date_parsed"]
        )
    ]

    for _, row in payment_before_issue.iterrows():

        add_issue(
            issues,
            row["id_payment"],
            "Payment Before Invoice Date",
            "Review",
            "Payment date is earlier than invoice issue date",
            "Verify dates and transaction records",
            record_type="Payment"
        )

    # -----------------------------------------------------
    # 14. Issue Summary
    # -----------------------------------------------------

    issues_df = pd.DataFrame(issues)

    if issues_df.empty:

        issue_summary = pd.DataFrame(
            columns=[
                "record_type",
                "issue_type",
                "severity",
                "affected_records"
            ]
        )

    else:

        issue_summary = (
            issues_df.groupby(
                [
                    "record_type",
                    "issue_type",
                    "severity"
                ]
            )
            .agg(
                affected_records=(
                    "record_id",
                    "nunique"
                )
            )
            .reset_index()
            .sort_values(
                [
                    "record_type",
                    "affected_records"
                ],
                ascending=[True, False]
            )
        )

    exact_extra_records = payments.duplicated(
        subset=duplicate_columns,
        keep="first"
    ).sum()

    # -----------------------------------------------------
    # 15. General Summary
    # -----------------------------------------------------

    summary = pd.DataFrame([

        {
            "metric": "Total Payments",
            "value": len(payments)
        },

        {
            "metric": "Total Invoices",
            "value": len(invoices)
        },

        {
            "metric": "Missing Payment Values",
            "value": int(
                payments.isna().sum().sum()
            )
        },

        {
            "metric": "Negative Payments",
            "value": len(negative_payments)
        },

        {
            "metric": "Zero Payments",
            "value": len(zero_payments)
        },

        {
            "metric": "Duplicate Reference Groups",
            "value": len(reference_report)
        },

        {
            "metric": "Records With Duplicate References",
            "value": len(duplicate_reference_rows)
        },

        {
            "metric": "Exact Duplicate Extra Records",
            "value": int(exact_extra_records)
        },

        {
            "metric": "Invoices Without Payments",
            "value": int(
                (
                    reconciliation["raw_payment_count"] == 0
                ).sum()
            )
        },

        {
            "metric": "Overpaid Invoices - Raw",
            "value": int(
                (
                    reconciliation["raw_difference"]
                    < -TOLERANCE
                ).sum()
            )
        },

        {
            "metric": "Overpaid Invoices - Adjusted",
            "value": int(
                (
                    reconciliation["adjusted_difference"]
                    < -TOLERANCE
                ).sum()
            )
        },

        {
            "metric": "Total Issue Instances",
            "value": len(issues_df)
        }

    ])

    # -----------------------------------------------------
    # 16. Payment Data Profile
    # -----------------------------------------------------

    data_profile = pd.DataFrame({

        "column": payments.columns,

        "data_type": [
            str(payments[col].dtype)
            for col in payments.columns
        ],

        "missing_values": [
            int(payments[col].isna().sum())
            for col in payments.columns
        ],

        "unique_values": [
            int(payments[col].nunique(dropna=True))
            for col in payments.columns
        ]

    })

    # -----------------------------------------------------
    # 17. Export Excel Report
    # -----------------------------------------------------

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        summary.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        issue_summary.to_excel(
            writer,
            sheet_name="Issue Summary",
            index=False
        )

        issues_df.to_excel(
            writer,
            sheet_name="Detailed Findings",
            index=False
        )

        reconciliation.to_excel(
            writer,
            sheet_name="Reconciliation",
            index=False
        )

        reference_report.to_excel(
            writer,
            sheet_name="Duplicate References",
            index=False
        )

        exact_duplicate_groups.to_excel(
            writer,
            sheet_name="Exact Duplicate Groups",
            index=False
        )

        method_report.to_excel(
            writer,
            sheet_name="Payment Methods",
            index=False
        )

        bank_report.to_excel(
            writer,
            sheet_name="Bank Names",
            index=False
        )

        status_report.to_excel(
            writer,
            sheet_name="Invoice Status",
            index=False
        )

        data_profile.to_excel(
            writer,
            sheet_name="Data Profile",
            index=False
        )

    # -----------------------------------------------------
    # 18. Console Output
    # -----------------------------------------------------

    print("\n" + "=" * 55)

    print("PAYMENT DATA QUALITY ANALYSIS")

    print("=" * 55)

    print("Total payments:", len(payments))

    print("Total invoices:", len(invoices))

    print(
        "\nNegative payments:",
        len(negative_payments)
    )

    print(
        "Zero payments:",
        len(zero_payments)
    )

    print(
        "Duplicate reference groups:",
        len(reference_report)
    )

    print(
        "Records with duplicate references:",
        len(duplicate_reference_rows)
    )

    print(
        "Exact duplicate extra records:",
        int(exact_extra_records)
    )

    print(
        "Invoices without payments:",
        int(
            (
                reconciliation["raw_payment_count"] == 0
            ).sum()
        )
    )

    print(
        "Overpaid invoices - Raw:",
        int(
            (
                reconciliation["raw_difference"]
                < -TOLERANCE
            ).sum()
        )
    )

    print(
        "Overpaid invoices - Adjusted:",
        int(
            (
                reconciliation["adjusted_difference"]
                < -TOLERANCE
            ).sum()
        )
    )

    print("\nIssue Summary:")

    print(
        issue_summary.to_string(index=False)
    )

    print("\nReport saved to:")

    print(OUTPUT_FILE)

    print("\nOriginal database was NOT modified.")


# =========================================================
# Run Script
# =========================================================

if __name__ == "__main__":

    run_payment_quality()
