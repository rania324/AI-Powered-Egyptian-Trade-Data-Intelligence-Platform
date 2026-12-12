
import sys
from pathlib import Path
from datetime import date

import pandas as pd
import re

# Allow importing database.py from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


# =========================================================
# Configuration
# =========================================================

TABLE_NAME = "employees"
OUTPUT_FILE = PROJECT_ROOT / "employee_quality_report.xlsx"

PHONE_PATTERN = re.compile(r"^01[0125]\d{8}$")

EMAIL_PATTERN = re.compile(
    r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
)

TEXT_COLUMNS = [
    "name_ar",
    "job_title",
    "department",
    "phone",
    "email",
]

REQUIRED_CHECK_COLUMNS = [
    "name_ar",
    "job_title",
    "department",
    "phone",
    "email",
    "hire_date",
]


# =========================================================
# Helper functions
# =========================================================

def add_finding(
    findings,
    employee_id,
    issue_type,
    severity,
    column,
    description,
    value=None,
):
    findings.append({
        "employee_id": employee_id,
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


# =========================================================
# Main quality analysis
# =========================================================

def analyze_employees():

    print("=" * 65)
    print("EMPLOYEES DATA QUALITY ANALYSIS")
    print("=" * 65)

    print("\nLoading employees table...")

    df = load_table(TABLE_NAME)

    if df is None or df.empty:
        print("No employee records found.")
        return

    print(f"Total employees: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    print("\nAvailable columns:")
    print(list(df.columns))

    required_columns = [
        "id",
        "name_ar",
        "job_title",
        "department",
        "phone",
        "email",
        "hire_date",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    findings = []

    today = pd.Timestamp(date.today())

    # -----------------------------------------------------
    # 1. Missing values
    # -----------------------------------------------------

    print("\nChecking missing values...")

    for column in REQUIRED_CHECK_COLUMNS:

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

    # -----------------------------------------------------
    # 2. Phone number validation
    # -----------------------------------------------------

    print("Checking phone numbers...")

    for _, row in df.iterrows():

        phone = row["phone"]

        if pd.isna(phone):
            continue

        phone = str(phone).strip()

        if not PHONE_PATTERN.fullmatch(phone):

            add_finding(
                findings,
                row["id"],
                "Invalid Phone Number",
                "High",
                "phone",
                "Phone must contain exactly 11 digits "
                "and start with 010, 011, 012, or 015.",
                phone,
            )

    # -----------------------------------------------------
    # 3. Email validation
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # 4. Future hire dates
    # -----------------------------------------------------

    print("Checking hire dates...")

    hire_dates = pd.to_datetime(
        df["hire_date"],
        errors="coerce"
    )

    for index, hire_date in hire_dates.items():

        if pd.isna(hire_date):
            continue

        if hire_date.normalize() > today:

            row = df.loc[index]

            add_finding(
                findings,
                row["id"],
                "Future Hire Date",
                "Review",
                "hire_date",
                f"Hire date {hire_date.date()} is later "
                f"than the current date {today.date()}.",
                str(hire_date.date()),
            )

    # -----------------------------------------------------
    # 5. Text formatting
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # 6. Duplicate phone numbers and emails
    # -----------------------------------------------------

    print("Checking duplicate identifiers...")

    identifier_columns = ["phone", "email"]

    for column in identifier_columns:

        valid_values = df[column].dropna().map(normalize_value)

        valid_values = valid_values[
            valid_values != ""
        ]

        duplicated_values = valid_values[
            valid_values.duplicated(keep=False)
        ].unique()

        for duplicate_value in duplicated_values:

            matching_rows = df[
                df[column].map(normalize_value)
                == duplicate_value
            ]

            employee_ids = matching_rows["id"].tolist()

            for _, row in matching_rows.iterrows():

                add_finding(
                    findings,
                    row["id"],
                    "Duplicate Identifier Review",
                    "Review",
                    column,
                    f"Duplicate {column} found among employee "
                    f"IDs: {employee_ids}. This requires verification.",
                    row[column],
                )

    # -----------------------------------------------------
    # 7. Column profile
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # 8. Findings DataFrame
    # -----------------------------------------------------

    findings_df = pd.DataFrame(findings)

    if findings_df.empty:

        findings_df = pd.DataFrame(columns=[
            "employee_id",
            "issue_type",
            "severity",
            "column",
            "value",
            "description",
        ])

    # -----------------------------------------------------
    # 9. Issue summary
    # -----------------------------------------------------

    if not findings_df.empty:

        issue_summary = (
            findings_df
            .groupby(
                ["issue_type", "severity"],
                dropna=False
            )
            .agg(
                affected_records=("employee_id", "nunique"),
                issue_instances=("employee_id", "size"),
            )
            .reset_index()
        )

        unique_affected = findings_df[
            "employee_id"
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
        unique_affected / len(df) * 100, 2
    )

    # -----------------------------------------------------
    # 10. Unique affected employees
    # -----------------------------------------------------

    if not findings_df.empty:

        affected_ids = findings_df[
            "employee_id"
        ].dropna().unique()

        affected_employees = df[
            df["id"].isin(affected_ids)
        ].copy()

    else:

        affected_employees = df.iloc[0:0].copy()

    # -----------------------------------------------------
    # 11. Print results
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("EMPLOYEE QUALITY SUMMARY")
    print("=" * 65)

    print(f"Total employees: {len(df)}")
    print(f"Unique affected employees: {unique_affected}")
    print(f"Affected percentage: {affected_percentage}%")
    print(f"High severity issue instances: {high_issues}")
    print(f"Review issue instances: {review_issues}")
    print(f"Total issue instances: {len(findings_df)}")

    if not issue_summary.empty:
        print("\nIssue breakdown:")
        print(issue_summary.to_string(index=False))

    # -----------------------------------------------------
    # 12. Export Excel report
    # -----------------------------------------------------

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

        affected_employees.to_excel(
            writer,
            sheet_name="Unique Employees",
            index=False
        )

    print("\nReport created successfully:")
    print(OUTPUT_FILE)

    print("\nOriginal database was not modified.")
    print("=" * 65)


if __name__ == "__main__":
    analyze_employees()
