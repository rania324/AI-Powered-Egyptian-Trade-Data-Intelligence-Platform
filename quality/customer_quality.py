
import sys
import re
from pathlib import Path

import pandas as pd

# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table

OUTPUT_FILE = PROJECT_ROOT / "customer_quality_report.xlsx"


# =========================================================
# 2. VALIDATION FUNCTIONS
# =========================================================

def is_missing(value):

    if pd.isna(value):
        return True

    return str(value).strip() == ""


def normalize_text(value):

    if is_missing(value):
        return ""

    return str(value).strip()


def validate_egyptian_phone(value):

    if is_missing(value):
        return False

    phone = re.sub(r"[\s\-()]", "", str(value))

    return bool(
        re.fullmatch(r"01[0125]\d{8}", phone)
    )


def validate_tax_id(value):

    if is_missing(value):
        return False

    tax_id = re.sub(r"\s+", "", str(value))

    return bool(
        re.fullmatch(r"\d{9}", tax_id)
    )


def validate_email(value):

    if is_missing(value):
        return False

    email = str(value).strip()

    pattern = (
        r"^[A-Za-z0-9._%+\-]+@"
        r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"
    )

    return bool(re.fullmatch(pattern, email))


# =========================================================
# 3. LOAD CUSTOMER DATA
# =========================================================

def load_customers():

    print("\nLoading customers table...")

    df = load_table("customers")

    if df is None or df.empty:
        raise ValueError("Customers table is empty.")

    print("Total customers:", len(df))
    print("Total columns:", len(df.columns))

    print("\nAvailable columns:")
    print(df.columns.tolist())

    return df


# =========================================================
# 4. MISSING VALUE DETECTION
# =========================================================

def detect_missing_values(df):

    findings = []

    for column in df.columns:

        if column.lower() == "id":
            continue

        mask = df[column].apply(is_missing)

        for _, row in df.loc[mask].iterrows():

            findings.append({

                "record_id": row["id"],

                "issue_type": "Missing Value",

                "severity": "Review",

                "column": column,

                "value": row[column],

                "description": (
                    f"Missing value detected in {column}"
                )

            })

    return findings


# =========================================================
# 5. PHONE VALIDATION
# =========================================================

def detect_invalid_phones(df):

    findings = []

    if "phone" not in df.columns:
        return findings

    for _, row in df.iterrows():

        value = row["phone"]

        if is_missing(value):
            continue

        if not validate_egyptian_phone(value):

            findings.append({

                "record_id": row["id"],

                "issue_type": "Invalid Phone Number",

                "severity": "High",

                "column": "phone",

                "value": value,

                "description": (
                    "Phone must contain 11 digits "
                    "and start with 010, 011, 012 or 015"
                )

            })

    return findings


# =========================================================
# 6. TAX ID VALIDATION
# =========================================================

def detect_invalid_tax_ids(df):

    findings = []

    if "tax_id" not in df.columns:
        return findings

    for _, row in df.iterrows():

        value = row["tax_id"]

        if is_missing(value):
            continue

        if not validate_tax_id(value):

            findings.append({

                "record_id": row["id"],

                "issue_type": "Invalid Tax ID",

                "severity": "High",

                "column": "tax_id",

                "value": value,

                "description": (
                    "Tax ID must contain exactly 9 digits"
                )

            })

    return findings


# =========================================================
# 7. EMAIL VALIDATION
# =========================================================

def detect_invalid_emails(df):

    findings = []

    if "email" not in df.columns:
        return findings

    for _, row in df.iterrows():

        value = row["email"]

        if is_missing(value):
            continue

        if not validate_email(value):

            findings.append({

                "record_id": row["id"],

                "issue_type": "Invalid Email",

                "severity": "High",

                "column": "email",

                "value": value,

                "description": (
                    "Email address has an invalid format"
                )

            })

    return findings


# =========================================================
# 8. TEXT FORMAT VALIDATION
# =========================================================

def detect_text_format_issues(df):

    findings = []

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:

        if column.lower() == "id":
            continue

        for _, row in df.iterrows():

            value = row[column]

            if is_missing(value):
                continue

            text = str(value)

            if text != text.strip():

                findings.append({

                    "record_id": row["id"],

                    "issue_type": "Leading or Trailing Spaces",

                    "severity": "Review",

                    "column": column,

                    "value": value,

                    "description": (
                        "Text contains unnecessary "
                        "leading or trailing spaces"
                    )

                })

            if re.search(r"\s{2,}", text):

                findings.append({

                    "record_id": row["id"],

                    "issue_type": "Multiple Consecutive Spaces",

                    "severity": "Review",

                    "column": column,

                    "value": value,

                    "description": (
                        "Text contains multiple consecutive spaces"
                    )

                })

            if re.search(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", text):

                findings.append({

                    "record_id": row["id"],

                    "issue_type": "Invalid Control Characters",

                    "severity": "Review",

                    "column": column,

                    "value": value,

                    "description": (
                        "Text contains unexpected control characters"
                    )

                })

    return findings


# =========================================================
# 9. DUPLICATE IDENTIFIER VALIDATION
# =========================================================

def detect_duplicate_identifiers(df):

    findings = []

    identifier_columns = [
        "tax_id",
        "commercial_reg",
        "phone",
        "email"
    ]

    for column in identifier_columns:

        if column not in df.columns:
            continue

        valid = df[
            df[column].notna()
        ].copy()

        valid[column] = (
            valid[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        valid = valid[
            valid[column] != ""
        ]

        duplicate_mask = valid.duplicated(
            subset=[column],
            keep=False
        )

        duplicate_rows = valid[duplicate_mask]

        for value, group in duplicate_rows.groupby(column):

            ids = group["id"].tolist()

            for record_id in ids:

                findings.append({

                    "record_id": record_id,

                    "issue_type": "Duplicate Identifier",

                    "severity": "Review",

                    "column": column,

                    "value": value,

                    "description": (
                        f"Identifier shared by customer IDs: {ids}"
                    )

                })

    return findings


# =========================================================
# 10. COLUMN PROFILE
# =========================================================

def create_column_profile(df):

    rows = []

    for column in df.columns:

        missing = int(
            df[column].apply(is_missing).sum()
        )

        unique = int(
            df[column].nunique(dropna=True)
        )

        rows.append({

            "column": column,

            "data_type": str(df[column].dtype),

            "total_records": len(df),

            "missing_values": missing,

            "missing_percentage": round(
                missing / len(df) * 100,
                2
            ),

            "unique_values": unique

        })

    return pd.DataFrame(rows)


# =========================================================
# 11. BUILD FINDINGS
# =========================================================

def build_findings(df):

    findings = []

    print("\nChecking missing values...")
    findings.extend(detect_missing_values(df))

    print("Checking phone numbers...")
    findings.extend(detect_invalid_phones(df))

    print("Checking tax IDs...")
    findings.extend(detect_invalid_tax_ids(df))

    print("Checking email addresses...")
    findings.extend(detect_invalid_emails(df))

    print("Checking text formats...")
    findings.extend(detect_text_format_issues(df))

    print("Checking duplicate identifiers...")
    findings.extend(detect_duplicate_identifiers(df))

    columns = [
        "record_id",
        "issue_type",
        "severity",
        "column",
        "value",
        "description"
    ]

    return pd.DataFrame(
        findings,
        columns=columns
    )


# =========================================================
# 12. ISSUE SUMMARY
# =========================================================

def create_issue_summary(findings):

    if findings.empty:

        return pd.DataFrame(
            columns=[
                "issue_type",
                "severity",
                "affected_records",
                "issue_instances"
            ]
        )

    summary = (

        findings
        .groupby(
            ["issue_type", "severity"],
            as_index=False
        )
        .agg(

            affected_records=(
                "record_id",
                "nunique"
            ),

            issue_instances=(
                "record_id",
                "count"
            )

        )

    )

    return summary


# =========================================================
# 13. UNIQUE AFFECTED CUSTOMERS
# =========================================================

def create_unique_summary(df, findings):

    total_customers = len(df)

    if findings.empty:

        unique_affected = 0

    else:

        unique_affected = (
            findings["record_id"]
            .nunique()
        )

    percentage = (

        unique_affected / total_customers * 100

        if total_customers > 0

        else 0

    )

    return pd.DataFrame([{

        "total_customers": total_customers,

        "unique_affected_customers": unique_affected,

        "affected_percentage": round(
            percentage,
            2
        ),

        "total_issue_instances": len(findings)

    }])


# =========================================================
# 14. EXPORT REPORT
# =========================================================

def export_report(
    profile,
    findings,
    summary,
    unique_summary
):

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        profile.to_excel(
            writer,
            sheet_name="Column Profile",
            index=False
        )

        findings.to_excel(
            writer,
            sheet_name="Detailed Findings",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Issue Summary",
            index=False
        )

        unique_summary.to_excel(
            writer,
            sheet_name="Unique Customers",
            index=False
        )

    print("\nExcel report exported successfully.")


# =========================================================
# 15. MAIN
# =========================================================

def main():

    print("=" * 70)

    print("CUSTOMERS DATA QUALITY ANALYSIS")

    print("=" * 70)

    df = load_customers()

    profile = create_column_profile(df)

    findings = build_findings(df)

    summary = create_issue_summary(findings)

    unique_summary = create_unique_summary(
        df,
        findings
    )

    export_report(
        profile,
        findings,
        summary,
        unique_summary
    )

    print("\n" + "=" * 70)

    print("CUSTOMER QUALITY SUMMARY")

    print("=" * 70)

    print(summary.to_string(index=False))

    print("\nUNIQUE AFFECTED CUSTOMERS")

    print(unique_summary.to_string(index=False))

    print("\nTotal customers:", len(df))

    print("Total findings:", len(findings))

    print("Output file:", OUTPUT_FILE)

    print("\nOriginal database was NOT modified.")

    print("=" * 70)


if __name__ == "__main__":
    main()
