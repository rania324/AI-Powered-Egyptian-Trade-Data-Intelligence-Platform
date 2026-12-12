
import sys
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


OUTPUT_FILE = PROJECT_ROOT / "invoice_quality_report_v2.xlsx"
AMOUNT_TOLERANCE = 0.02

REQUIRED_COLUMNS = [
    "invoice_no", "shipment_id", "issue_date", "due_date",
    "currency", "amount", "tax_amount", "total_amount", "status"
]


def add_issue(issues, row, issue_type, severity, description, column=None):
    issues.append({
        "invoice_id": row["id"],
        "invoice_no": row.get("invoice_no"),
        "shipment_id": row.get("shipment_id"),
        "issue_type": issue_type,
        "severity": severity,
        "column": column,
        "description": description
    })


def analyze_invoices():

    print("Loading invoice and shipment data...")

    df = load_table("invoices").copy()
    shipments = load_table("shipments").copy()

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    issues = []

    # --------------------------------------------------
    # 1. Data preparation
    # --------------------------------------------------

    for col in ["issue_date", "due_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ["amount", "tax_amount", "total_amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    shipment_ids = set(shipments["id"].dropna())

    shipment_lookup = shipments.set_index("id")["shipment_no"].to_dict()

    # --------------------------------------------------
    # 2. Missing required values
    # --------------------------------------------------

    for column in REQUIRED_COLUMNS:

        for _, row in df[df[column].isna()].iterrows():
            add_issue(
                issues, row,
                "Missing Required Value",
                "High",
                f"Required field '{column}' is missing.",
                column
            )

    # --------------------------------------------------
    # 3. Invoice number format
    # --------------------------------------------------

    pattern = re.compile(r"^INV-\d{4}-\d{6}$")

    for _, row in df.iterrows():

        value = row["invoice_no"]

        if pd.notna(value) and not pattern.fullmatch(str(value).strip()):
            add_issue(
                issues, row,
                "Invalid Invoice Number Format",
                "Medium",
                "Expected format: INV-YYYY-NNNNNN.",
                "invoice_no"
            )

    # --------------------------------------------------
    # 4. Duplicate invoice numbers
    # --------------------------------------------------

    duplicated_numbers = df[
        df["invoice_no"].notna()
        & df["invoice_no"].duplicated(keep=False)
    ].copy()

    for _, row in duplicated_numbers.iterrows():
        add_issue(
            issues, row,
            "Duplicate Invoice Number",
            "High",
            "Invoice number is used by more than one record.",
            "invoice_no"
        )

    duplicate_number_groups = (
        duplicated_numbers.groupby("invoice_no")
        .agg(
            records_count=("id", "count"),
            invoice_ids=("id", lambda x: ", ".join(map(str, x))),
            shipment_ids=("shipment_id",
                          lambda x: ", ".join(map(str, x)))
        )
        .reset_index()
    )

    # --------------------------------------------------
    # 5. Exact duplicate records, excluding ID
    # --------------------------------------------------

    comparison_columns = [c for c in df.columns if c != "id"]

    exact_duplicates = df[
        df.duplicated(subset=comparison_columns, keep=False)
    ].copy()

    for _, row in exact_duplicates.iterrows():
        add_issue(
            issues, row,
            "Exact Duplicate Record",
            "High",
            "Record is identical to another invoice except for ID."
        )

    # --------------------------------------------------
    # 6. Shipment reference validation
    # --------------------------------------------------

    for _, row in df.iterrows():

        shipment_id = row["shipment_id"]

        if pd.notna(shipment_id) and shipment_id not in shipment_ids:
            add_issue(
                issues, row,
                "Invalid Shipment Reference",
                "High",
                f"Shipment ID {shipment_id} does not exist.",
                "shipment_id"
            )

    # --------------------------------------------------
    # 7. Date validation
    # --------------------------------------------------

    today = pd.Timestamp.today().normalize()

    for _, row in df.iterrows():

        issue_date = row["issue_date"]
        due_date = row["due_date"]

        if pd.notna(issue_date) and pd.notna(due_date):
            if due_date < issue_date:
                add_issue(
                    issues, row,
                    "Invalid Date Logic",
                    "High",
                    "Due date is earlier than issue date.",
                    "due_date"
                )

        if pd.notna(issue_date) and issue_date.normalize() > today:
            add_issue(
                issues, row,
                "Future Issue Date",
                "Review",
                "Invoice issue date is in the future.",
                "issue_date"
            )

    # --------------------------------------------------
    # 8. Financial validation
    # --------------------------------------------------

    for _, row in df.iterrows():

        amount = row["amount"]
        tax = row["tax_amount"]
        total = row["total_amount"]

        for column, value in {
            "amount": amount,
            "tax_amount": tax,
            "total_amount": total
        }.items():

            if pd.notna(value) and value < 0:
                add_issue(
                    issues, row,
                    "Negative Financial Value",
                    "High",
                    f"{column} is negative: {value}.",
                    column
                )

            elif (
                pd.notna(value)
                and value == 0
                and column in ["amount", "total_amount"]
            ):
                add_issue(
                    issues, row,
                    "Zero Financial Value",
                    "Review",
                    f"{column} is zero.",
                    column
                )

        if pd.notna(amount) and pd.notna(tax) and pd.notna(total):

            expected_total = amount + tax

            if abs(total - expected_total) > AMOUNT_TOLERANCE:
                add_issue(
                    issues, row,
                    "Invoice Total Mismatch",
                    "High",
                    (
                        f"Expected {expected_total:.2f}, "
                        f"actual {total:.2f}."
                    ),
                    "total_amount"
                )

    # --------------------------------------------------
    # 9. Invoice notes vs linked shipment number
    # --------------------------------------------------

    shipment_pattern = re.compile(r"SH-\d{4}-\d{6}")

    for _, row in df.iterrows():

        notes = row.get("notes")

        if pd.isna(notes):
            continue

        match = shipment_pattern.search(str(notes))

        if match:
            noted_number = match.group(0)
            actual_number = shipment_lookup.get(row["shipment_id"])

            if (
                actual_number is not None
                and noted_number != actual_number
            ):
                add_issue(
                    issues, row,
                    "Shipment Number Mismatch in Notes",
                    "High",
                    (
                        f"Notes mention {noted_number}, "
                        f"but linked shipment is {actual_number}."
                    ),
                    "notes"
                )

    # --------------------------------------------------
    # 10. Analyze repeated shipment relationships
    # These are analytical observations, not automatic errors.
    # --------------------------------------------------

    shipment_groups = (
        df[df["shipment_id"].notna()]
        .groupby("shipment_id")
        .agg(
            invoice_count=("id", "count"),
            invoice_ids=("id", lambda x: ", ".join(map(str, x))),
            invoice_numbers=("invoice_no",
                             lambda x: ", ".join(map(str, x))),
            currencies=("currency",
                        lambda x: ", ".join(sorted(set(x.dropna().astype(str))))),
            currency_count=("currency", "nunique"),
            amounts=("amount",
                     lambda x: ", ".join(map(str, x))),
            tax_amounts=("tax_amount",
                         lambda x: ", ".join(map(str, x))),
            total_amounts=("total_amount",
                           lambda x: ", ".join(map(str, x)))
        )
        .reset_index()
    )

    multiple_invoice_shipments = shipment_groups[
        shipment_groups["invoice_count"] > 1
    ].copy()

    # --------------------------------------------------
    # 11. Same shipment + same financial values
    # Review only. Not automatically a confirmed duplicate.
    # --------------------------------------------------

    financial_groups = (
        df.dropna(subset=[
            "shipment_id", "amount", "tax_amount", "total_amount"
        ])
        .groupby([
            "shipment_id", "amount", "tax_amount", "total_amount"
        ], dropna=False)
    )

    same_financial_rows = []

    for keys, group in financial_groups:

        if len(group) <= 1:
            continue

        currencies = sorted(
            set(group["currency"].dropna().astype(str))
        )

        currency_conflict = len(currencies) > 1

        for _, row in group.iterrows():

            if currency_conflict:
                issue_type = "Same Financial Values - Currency Conflict"
                description = (
                    "Same shipment and financial amounts appear "
                    f"with different currencies: {', '.join(currencies)}."
                )
            else:
                issue_type = "Same Financial Values for Same Shipment"
                description = (
                    "Same shipment has multiple invoices with identical "
                    "amount, tax amount and total amount. Review required."
                )

            add_issue(
                issues, row,
                issue_type,
                "Review",
                description
            )

            same_financial_rows.append({
                "shipment_id": keys[0],
                "amount": keys[1],
                "tax_amount": keys[2],
                "total_amount": keys[3],
                "currency_list": ", ".join(currencies),
                "currency_conflict": currency_conflict,
                "invoice_count": len(group),
                "invoice_ids": ", ".join(map(str, group["id"])),
                "invoice_numbers": ", ".join(
                    group["invoice_no"].astype(str)
                )
            })

    same_financial_report = pd.DataFrame(same_financial_rows)

    # --------------------------------------------------
    # 12. Prepare issue data
    # --------------------------------------------------

    issues_df = pd.DataFrame(issues)

    if issues_df.empty:
        issues_df = pd.DataFrame(columns=[
            "invoice_id", "invoice_no", "shipment_id",
            "issue_type", "severity", "column", "description"
        ])

    affected_ids = issues_df["invoice_id"].dropna().unique()

    total_invoices = len(df)
    affected_count = len(affected_ids)

    affected_percentage = (
        affected_count / total_invoices * 100
        if total_invoices else 0
    )

    issue_summary = (
        issues_df.groupby(["issue_type", "severity"])
        .size()
        .reset_index(name="issue_instances")
        .sort_values("issue_instances", ascending=False)
    )

    # --------------------------------------------------
    # 13. Data profile
    # --------------------------------------------------

    profile = []

    for column in df.columns:

        missing = int(df[column].isna().sum())

        profile.append({
            "column": column,
            "data_type": str(df[column].dtype),
            "missing_count": missing,
            "missing_percentage": round(
                missing / total_invoices * 100, 2
            ) if total_invoices else 0,
            "unique_values": int(df[column].nunique(dropna=True))
        })

    profile_df = pd.DataFrame(profile)

    # --------------------------------------------------
    # 14. Summary
    # --------------------------------------------------

    summary_df = pd.DataFrame([
        {"Metric": "Total invoices", "Count": total_invoices},
        {"Metric": "Invoices with at least one finding", "Count": affected_count},
        {"Metric": "Affected invoices percentage", "Count": round(affected_percentage, 2)},
        {"Metric": "Total issue instances", "Count": len(issues_df)},
        {"Metric": "High severity issue instances",
         "Count": int((issues_df["severity"] == "High").sum())},
        {"Metric": "Medium severity issue instances",
         "Count": int((issues_df["severity"] == "Medium").sum())},
        {"Metric": "Review issue instances",
         "Count": int((issues_df["severity"] == "Review").sum())},
        {"Metric": "Unique duplicated invoice numbers",
         "Count": duplicated_numbers["invoice_no"].nunique()},
        {"Metric": "Exact duplicate records",
         "Count": len(exact_duplicates)},
        {"Metric": "Shipments with multiple invoices",
         "Count": len(multiple_invoice_shipments)},
        {"Metric": "Same financial value groups",
         "Count": len(same_financial_report)}
    ])

    # --------------------------------------------------
    # 15. Export Excel
    # --------------------------------------------------

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:

        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        issue_summary.to_excel(
            writer, sheet_name="Issue Summary", index=False
        )

        issues_df.to_excel(
            writer, sheet_name="Detailed Findings", index=False
        )

        duplicate_number_groups.to_excel(
            writer, sheet_name="Duplicate Invoice Numbers", index=False
        )

        exact_duplicates.to_excel(
            writer, sheet_name="Exact Duplicates", index=False
        )

        multiple_invoice_shipments.to_excel(
            writer, sheet_name="Shipment Analysis", index=False
        )

        same_financial_report.to_excel(
            writer, sheet_name="Same Financial Values", index=False
        )

        profile_df.to_excel(
            writer, sheet_name="Data Profile", index=False
        )

    # --------------------------------------------------
    # 16. Print results
    # --------------------------------------------------

    print("\nInvoice analysis completed!")

    print("\nOverall Summary:")
    print(summary_df.to_string(index=False))

    print("\nIssue Summary:")
    print(
        issue_summary.to_string(index=False)
        if not issue_summary.empty
        else "No findings."
    )

    print("\nRepeated shipment groups:")
    print(len(multiple_invoice_shipments))

    print("\nSame financial value groups:")
    print(len(same_financial_report))

    print("\nExcel report saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    analyze_invoices()

