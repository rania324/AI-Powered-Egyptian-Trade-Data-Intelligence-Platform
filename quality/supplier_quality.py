
import sys
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


OUTPUT_FILE = PROJECT_ROOT / "supplier_quality_report.xlsx"

REQUIRED_COLUMNS = [
    "id",
    "name_en",
    "country",
    "city",
    "contact_person",
    "email",
    "phone",
    "vat_no",
]

TEXT_COLUMNS = [
    "name_en",
    "country",
    "city",
    "contact_person",
    "email",
    "phone",
    "vat_no",
]

EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
)

# International phone format:
# Optional + followed by 8 to 15 digits.
PHONE_PATTERN = re.compile(r"^\+?[1-9]\d{7,14}$")


def add_finding(
    findings,
    supplier_id,
    issue_type,
    severity,
    column,
    description,
    value=None,
):
    findings.append({
        "supplier_id": supplier_id,
        "issue_type": issue_type,
        "severity": severity,
        "column": column,
        "value": value,
        "description": description,
    })


def normalize_value(value):
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def analyze_suppliers():

    print("=" * 65)
    print("SUPPLIERS DATA QUALITY ANALYSIS")
    print("=" * 65)

    print("\nLoading suppliers table...")

    df = load_table("suppliers")

    if df is None or df.empty:
        print("No supplier records found.")
        return

    print(f"Total suppliers: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    print("\nAvailable columns:")
    print(list(df.columns))

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    findings = []

    # --------------------------------------------------
    # 1. Missing values
    # --------------------------------------------------

    print("\nChecking missing values...")

    for column in TEXT_COLUMNS:

        missing_rows = df[df[column].isna()]

        for _, row in missing_rows.iterrows():

            add_finding(
                findings,
                row["id"],
                "Missing Value",
                "Review",
                column,
                f"{column} is missing.",
            )

    # --------------------------------------------------
    # 2. Email validation
    # --------------------------------------------------

    print("Checking email addresses...")

    for _, row in df.iterrows():

        email = row["email"]

        if pd.isna(email):
            continue

        email = str(email).strip()

        if not EMAIL_PATTERN.fullmatch(email):

            add_finding(
                findings,
                row["id"],
                "Invalid Email Format",
                "High",
                "email",
                "Email address does not match the expected format.",
                email,
            )

    # --------------------------------------------------
    # 3. International phone validation
    # --------------------------------------------------

    print("Checking international phone numbers...")

    for _, row in df.iterrows():

        phone = row["phone"]

        if pd.isna(phone):
            continue

        phone = str(phone).strip()

        # Remove spaces and common formatting characters
        normalized_phone = re.sub(
            r"[\s\-().]",
            "",
            phone
        )

        if not PHONE_PATTERN.fullmatch(normalized_phone):

            add_finding(
                findings,
                row["id"],
                "Invalid Phone Format",
                "High",
                "phone",
                "Phone should contain 8 to 15 digits, "
                "optionally preceded by +.",
                phone,
            )

    # --------------------------------------------------
    # 4. VAT number checks
    # --------------------------------------------------

    print("Checking VAT numbers...")

    for _, row in df.iterrows():

        vat = row["vat_no"]

        if pd.isna(vat):
            continue

        vat = str(vat)

        if vat != vat.strip():

            add_finding(
                findings,
                row["id"],
                "VAT Formatting Issue",
                "Review",
                "vat_no",
                "VAT number contains leading or trailing spaces.",
                vat,
            )

        normalized_vat = re.sub(
            r"[\s\-]",
            "",
            vat
        )

        if not normalized_vat or not re.search(
            r"[A-Za-z0-9]",
            normalized_vat
        ):

            add_finding(
                findings,
                row["id"],
                "Suspicious VAT Format",
                "Review",
                "vat_no",
                "VAT number does not contain a valid-looking "
                "alphanumeric value.",
                vat,
            )

    # --------------------------------------------------
    # 5. Text formatting
    # --------------------------------------------------

    print("Checking text formatting...")

    for column in TEXT_COLUMNS:

        for _, row in df.iterrows():

            value = row[column]

            if pd.isna(value):
                continue

            value = str(value)

            if value != value.strip():

                add_finding(
                    findings,
                    row["id"],
                    "Text Formatting Issue",
                    "Review",
                    column,
                    "Leading or trailing spaces detected.",
                    value,
                )

            if re.search(r"\s{2,}", value):

                add_finding(
                    findings,
                    row["id"],
                    "Text Formatting Issue",
                    "Review",
                    column,
                    "Multiple consecutive spaces detected.",
                    value,
                )

            if any(ord(char) < 32 for char in value):

                add_finding(
                    findings,
                    row["id"],
                    "Text Formatting Issue",
                    "Review",
                    column,
                    "Control characters detected.",
                    value,
                )

    # --------------------------------------------------
    # 6. Duplicate identifiers
    # --------------------------------------------------

    print("Checking duplicate identifiers...")

    identifier_columns = [
        "email",
        "phone",
        "vat_no",
    ]

    for column in identifier_columns:

        normalized = df[column].map(normalize_value)

        valid_values = normalized[normalized != ""]

        duplicated_values = valid_values[
            valid_values.duplicated(keep=False)
        ].unique()

        for duplicate_value in duplicated_values:

            matching_rows = df[
                normalized == duplicate_value
            ]

            supplier_ids = matching_rows["id"].tolist()

            for _, row in matching_rows.iterrows():

                add_finding(
                    findings,
                    row["id"],
                    "Duplicate Identifier Review",
                    "Review",
                    column,
                    f"Duplicate {column} found among supplier "
                    f"IDs: {supplier_ids}. Verify whether these "
                    f"records belong to the same supplier.",
                    row[column],
                )

    # --------------------------------------------------
    # 7. Duplicate names within the same country
    # --------------------------------------------------

    print("Checking repeated supplier names...")

    name_country = df.copy()

    name_country["_normalized_name"] = (
        name_country["name_en"].map(normalize_value)
    )

    name_country["_normalized_country"] = (
        name_country["country"].map(normalize_value)
    )

    valid_name_country = name_country[
        (name_country["_normalized_name"] != "")
        & (name_country["_normalized_country"] != "")
    ]

    duplicated_name_groups = valid_name_country[
        valid_name_country.duplicated(
            subset=[
                "_normalized_name",
                "_normalized_country",
            ],
            keep=False,
        )
    ]

    for _, group in duplicated_name_groups.groupby(
        ["_normalized_name", "_normalized_country"]
    ):

        supplier_ids = group["id"].tolist()

        for _, row in group.iterrows():

            add_finding(
                findings,
                row["id"],
                "Repeated Supplier Name Review",
                "Review",
                "name_en",
                f"Same supplier name found in the same country "
                f"for IDs: {supplier_ids}.",
                row["name_en"],
            )

    # --------------------------------------------------
    # 8. Column profile
    # --------------------------------------------------

    profile_rows = []

    for column in df.columns:

        profile_rows.append({
            "column": column,
            "data_type": str(df[column].dtype),
            "total_records": len(df),
            "missing_count": int(df[column].isna().sum()),
            "missing_percentage": round(
                df[column].isna().mean() * 100, 2
            ),
            "unique_values": int(df[column].nunique()),
        })

    profile_df = pd.DataFrame(profile_rows)

    # --------------------------------------------------
    # 9. Findings report
    # --------------------------------------------------

    findings_df = pd.DataFrame(findings)

    if findings_df.empty:

        findings_df = pd.DataFrame(columns=[
            "supplier_id",
            "issue_type",
            "severity",
            "column",
            "value",
            "description",
        ])

    # --------------------------------------------------
    # 10. Issue summary
    # --------------------------------------------------

    if not findings_df.empty:

        issue_summary = (
            findings_df
            .groupby(["issue_type", "severity"])
            .agg(
                affected_records=("supplier_id", "nunique"),
                issue_instances=("supplier_id", "size"),
            )
            .reset_index()
        )

        unique_affected = findings_df[
            "supplier_id"
        ].nunique()

        high_issues = int(
            (findings_df["severity"] == "High").sum()
        )

        review_issues = int(
            (findings_df["severity"] == "Review").sum()
        )

    else:

        issue_summary = pd.DataFrame(columns=[
            "issue_type",
            "severity",
            "affected_records",
            "issue_instances",
        ])

        unique_affected = 0
        high_issues = 0
        review_issues = 0

    affected_percentage = round(
        unique_affected / len(df) * 100,
        2
    )

    # --------------------------------------------------
    # 11. Unique affected suppliers
    # --------------------------------------------------

    affected_ids = (
        findings_df["supplier_id"].dropna().unique()
        if not findings_df.empty
        else []
    )

    affected_suppliers = df[
        df["id"].isin(affected_ids)
    ].copy()

    # --------------------------------------------------
    # 12. Print summary
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("SUPPLIER QUALITY SUMMARY")
    print("=" * 65)

    print(f"Total suppliers: {len(df)}")
    print(f"Unique affected suppliers: {unique_affected}")
    print(f"Affected percentage: {affected_percentage}%")
    print(f"High severity issue instances: {high_issues}")
    print(f"Review issue instances: {review_issues}")
    print(f"Total issue instances: {len(findings_df)}")

    if not issue_summary.empty:

        print("\nIssue breakdown:")
        print(issue_summary.to_string(index=False))

    # --------------------------------------------------
    # 13. Export Excel
    # --------------------------------------------------

    print("\nExporting Excel report...")

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        profile_df.to_excel(
            writer,
            sheet_name="Column Profile",
            index=False
        )

        findings_df.to_excel(
            writer,
            sheet_name="Detailed Findings",
            index=False
        )

        issue_summary.to_excel(
            writer,
            sheet_name="Issue Summary",
            index=False
        )

        affected_suppliers.to_excel(
            writer,
            sheet_name="Unique Suppliers",
            index=False
        )

    print("\nReport created successfully:")
    print(OUTPUT_FILE)

    print("\nOriginal database was NOT modified.")
    print("=" * 65)


if __name__ == "__main__":
    analyze_suppliers()
