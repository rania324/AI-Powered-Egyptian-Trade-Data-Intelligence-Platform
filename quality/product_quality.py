
import sys
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


OUTPUT_FILE = PROJECT_ROOT / "product_quality_report.xlsx"

REQUIRED_COLUMNS = [
    "id",
    "name_ar",
    "name_en",
    "category",
    "unit",
    "hs_code",
]

TEXT_COLUMNS = [
    "name_ar",
    "name_en",
    "category",
    "unit",
    "hs_code",
]

# HS code must contain exactly 8 digits.
HS_PATTERN = re.compile(r"^\d{8}$")


def add_finding(
    findings,
    product_id,
    issue_type,
    severity,
    column,
    description,
    value=None,
):
    findings.append({
        "product_id": product_id,
        "issue_type": issue_type,
        "severity": severity,
        "column": column,
        "value": value,
        "description": description,
    })


def normalize_value(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower()
    )


def analyze_products():

    print("=" * 65)
    print("PRODUCTS DATA QUALITY ANALYSIS")
    print("=" * 65)

    print("\nLoading products table...")

    df = load_table("products")

    if df is None or df.empty:
        print("No product records found.")
        return

    print(f"Total products: {len(df)}")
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

    # Keep HS codes as strings to preserve leading zeros.
    df["hs_code"] = df["hs_code"].astype("string")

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
    # 2. HS code validation
    # --------------------------------------------------

    print("Checking HS codes...")

    for _, row in df.iterrows():

        hs_code = row["hs_code"]

        if pd.isna(hs_code):
            continue

        hs_code = str(hs_code).strip()

        if not HS_PATTERN.fullmatch(hs_code):

            add_finding(
                findings,
                row["id"],
                "Invalid HS Code",
                "High",
                "hs_code",
                "HS code must contain exactly 8 digits.",
                hs_code,
            )

    # --------------------------------------------------
    # 3. Text formatting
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
    # 4. Exact duplicate product records
    # --------------------------------------------------

    print("Checking exact duplicate product records...")

    comparison_columns = [
        "name_ar",
        "name_en",
        "category",
        "unit",
        "hs_code",
    ]

    normalized_df = df.copy()

    for column in comparison_columns:
        normalized_df[column] = (
            normalized_df[column].map(normalize_value)
        )

    duplicate_rows = normalized_df[
        normalized_df.duplicated(
            subset=comparison_columns,
            keep=False,
        )
    ]

    for _, group in duplicate_rows.groupby(
        comparison_columns,
        dropna=False,
    ):

        product_ids = group["id"].tolist()

        for _, row in group.iterrows():

            add_finding(
                findings,
                row["id"],
                "Exact Duplicate Product Review",
                "Review",
                "product",
                f"Identical product details found for IDs: "
                f"{product_ids}.",
            )

    # --------------------------------------------------
    # 5. Repeated HS codes
    # --------------------------------------------------

    print("Checking repeated HS codes...")

    valid_hs = normalized_df[
        normalized_df["hs_code"].str.fullmatch(
            r"\d{8}",
            na=False,
        )
    ]

    repeated_hs = valid_hs[
        valid_hs.duplicated(
            subset=["hs_code"],
            keep=False,
        )
    ]

    for hs_code, group in repeated_hs.groupby("hs_code"):

        product_ids = group["id"].tolist()

        # Repeated HS codes are review cases,
        # not automatically product duplicates.
        for _, row in group.iterrows():

            add_finding(
                findings,
                row["id"],
                "Repeated HS Code Review",
                "Review",
                "hs_code",
                f"HS code {hs_code} is shared by product IDs "
                f"{product_ids}. Verify product classification.",
                hs_code,
            )

    # --------------------------------------------------
    # 6. Repeated product names
    # --------------------------------------------------

    print("Checking repeated product names...")

    name_columns = ["name_ar", "name_en"]

    for column in name_columns:

        valid_names = normalized_df[
            normalized_df[column] != ""
        ]

        duplicated_names = valid_names[
            valid_names.duplicated(
                subset=[column],
                keep=False,
            )
        ]

        for name, group in duplicated_names.groupby(column):

            product_ids = group["id"].tolist()

            for _, row in group.iterrows():

                add_finding(
                    findings,
                    row["id"],
                    "Repeated Product Name Review",
                    "Review",
                    column,
                    f"Repeated product name found for IDs: "
                    f"{product_ids}. Verify category, unit, "
                    f"and HS code.",
                    row[column],
                )

    # --------------------------------------------------
    # 7. Column profile
    # --------------------------------------------------

    profile_rows = []

    for column in df.columns:

        profile_rows.append({
            "column": column,
            "data_type": str(df[column].dtype),
            "total_records": len(df),
            "missing_count": int(df[column].isna().sum()),
            "missing_percentage": round(
                df[column].isna().mean() * 100,
                2,
            ),
            "unique_values": int(df[column].nunique()),
        })

    profile_df = pd.DataFrame(profile_rows)

    # --------------------------------------------------
    # 8. Findings report
    # --------------------------------------------------

    findings_df = pd.DataFrame(findings)

    if findings_df.empty:

        findings_df = pd.DataFrame(columns=[
            "product_id",
            "issue_type",
            "severity",
            "column",
            "value",
            "description",
        ])

    # --------------------------------------------------
    # 9. Issue summary
    # --------------------------------------------------

    if not findings_df.empty:

        issue_summary = (
            findings_df
            .groupby(["issue_type", "severity"])
            .agg(
                affected_records=("product_id", "nunique"),
                issue_instances=("product_id", "size"),
            )
            .reset_index()
        )

        unique_affected = findings_df[
            "product_id"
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
        2,
    )

    # --------------------------------------------------
    # 10. Unique affected products
    # --------------------------------------------------

    affected_ids = (
        findings_df["product_id"].dropna().unique()
        if not findings_df.empty
        else []
    )

    affected_products = df[
        df["id"].isin(affected_ids)
    ].copy()

    # --------------------------------------------------
    # 11. Print results
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("PRODUCT QUALITY SUMMARY")
    print("=" * 65)

    print(f"Total products: {len(df)}")
    print(f"Unique affected products: {unique_affected}")
    print(f"Affected percentage: {affected_percentage}%")
    print(f"High severity issue instances: {high_issues}")
    print(f"Review issue instances: {review_issues}")
    print(f"Total issue instances: {len(findings_df)}")

    if not issue_summary.empty:

        print("\nIssue breakdown:")
        print(issue_summary.to_string(index=False))

    # --------------------------------------------------
    # 12. Export Excel
    # --------------------------------------------------

    print("\nExporting Excel report...")

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl",
    ) as writer:

        profile_df.to_excel(
            writer,
            sheet_name="Column Profile",
            index=False,
        )

        findings_df.to_excel(
            writer,
            sheet_name="Detailed Findings",
            index=False,
        )

        issue_summary.to_excel(
            writer,
            sheet_name="Issue Summary",
            index=False,
        )

        affected_products.to_excel(
            writer,
            sheet_name="Unique Products",
            index=False,
        )

    print("\nReport created successfully:")
    print(OUTPUT_FILE)

    print("\nOriginal database was NOT modified.")
    print("=" * 65)


if __name__ == "__main__":
    analyze_products()
