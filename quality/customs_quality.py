
import sys
import re
import unicodedata
from pathlib import Path
from itertools import combinations

import pandas as pd
from rapidfuzz import fuzz


# =========================================================
# 1. PROJECT PATH AND DATABASE IMPORT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


# =========================================================
# 2. CONFIGURATION
# =========================================================

OFFICER_SIMILARITY_THRESHOLD = 80

OUTPUT_FILE = PROJECT_ROOT / "customs_quality_report.xlsx"


# =========================================================
# 3. ARABIC TEXT NORMALIZATION
# =========================================================

def normalize_arabic(value):

    if pd.isna(value):
        return ""

    text = str(value).strip()

    # Remove Arabic diacritics
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    # Remove tatweel
    text = text.replace("ـ", "")

    # Normalize Arabic characters
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")

    # Normalize spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================================
# 4. LOAD DATABASE TABLES
# =========================================================

print("=" * 65)
print("CUSTOMS DATA QUALITY ANALYSIS")
print("=" * 65)

print("\nLoading database tables...")

declarations = load_table("customs_declarations")
shipments = load_table("shipments")
products = load_table("products")

print("Customs declarations:", len(declarations))
print("Shipments:", len(shipments))
print("Products:", len(products))


# =========================================================
# 5. MERGE DATA
# =========================================================

shipments_renamed = shipments.rename(
    columns={
        "id": "shipment_row_id"
    }
)

products_renamed = products.rename(
    columns={
        "id": "product_row_id",
        "hs_code": "product_hs_code"
    }
)

data = declarations.merge(
    shipments_renamed[
        [
            "shipment_row_id",
            "product_id",
            "shipment_type",
            "ship_date",
            "arrival_date"
        ]
    ],
    left_on="shipment_id",
    right_on="shipment_row_id",
    how="left"
)

data = data.merge(
    products_renamed[
        [
            "product_row_id",
            "product_hs_code"
        ]
    ],
    left_on="product_id",
    right_on="product_row_id",
    how="left"
)

# Convert dates
for col in [
    "release_date",
    "ship_date",
    "arrival_date"
]:
    data[col] = pd.to_datetime(
        data[col],
        errors="coerce"
    )

# Normalize HS codes as strings
data["hs_code_clean"] = (
    data["hs_code"]
    .astype("string")
    .str.strip()
)

data["product_hs_clean"] = (
    data["product_hs_code"]
    .astype("string")
    .str.strip()
)


# =========================================================
# 6. ISSUE MANAGEMENT
# =========================================================

issues = []


def add_issue(mask, issue_type, severity, details):

    mask = mask.fillna(False)

    affected = data.loc[mask]

    for _, row in affected.iterrows():

        if callable(details):
            issue_details = details(row)
        else:
            issue_details = details

        issues.append({
            "record_type": "Customs Declaration",
            "record_id": row["id"],
            "declaration_no": row["declaration_no"],
            "shipment_id": row["shipment_id"],
            "issue_type": issue_type,
            "severity": severity,
            "details": issue_details
        })


# =========================================================
# 7. MISSING VALUES
# =========================================================

print("\nChecking missing values...")

required_columns = [
    "declaration_no",
    "shipment_id",
    "customs_office",
    "hs_code",
    "declared_value",
    "duty_amount",
    "release_date",
    "officer_name"
]

for col in required_columns:

    missing_mask = declarations[col].isna()

    for _, row in declarations.loc[missing_mask].iterrows():

        issues.append({
            "record_type": "Customs Declaration",
            "record_id": row["id"],
            "declaration_no": row["declaration_no"],
            "shipment_id": row["shipment_id"],
            "issue_type": "Missing Required Value",
            "severity": "High",
            "details": f"Missing value in column: {col}"
        })


# =========================================================
# 8. DECLARATION NUMBER FORMAT
# =========================================================

print("Checking declaration number format...")

valid_declaration_number = (
    data["declaration_no"]
    .astype("string")
    .str.fullmatch(
        r"CD-\d{4}-\d{6}",
        na=False
    )
)

add_issue(
    ~valid_declaration_number,
    "Invalid Declaration Number Format",
    "High",
    "Expected format: CD-YYYY-NNNNNN"
)


# =========================================================
# 9. SMART DUPLICATE DECLARATION ANALYSIS
# =========================================================

print("Analyzing duplicate declaration numbers...")

comparison_columns = [
    col for col in declarations.columns
    if col != "id"
]

# Exclude officer_name to identify other field differences
non_name_columns = [
    col for col in comparison_columns
    if col != "officer_name"
]

duplicated = declarations[
    declarations["declaration_no"].duplicated(
        keep=False
    )
].copy()

duplicate_groups = []
officer_variations = []
actual_conflicts = []

duplicate_issue_rows = []

for declaration_no, group in duplicated.groupby(
    "declaration_no"
):

    group = group.sort_values("id")

    # Check whether all fields except ID are identical
    exact_duplicate = (
        len(
            group.drop_duplicates(
                subset=comparison_columns
            )
        ) == 1
    )

    # Check whether all non-name fields are identical
    same_non_name_fields = (
        len(
            group.drop_duplicates(
                subset=non_name_columns
            )
        ) == 1
    )

    names = group["officer_name"].fillna("").tolist()

    normalized_names = [
        normalize_arabic(name)
        for name in names
    ]

    pair_scores = []

    for i, j in combinations(
        range(len(group)), 2
    ):

        score = fuzz.ratio(
            normalized_names[i],
            normalized_names[j]
        )

        pair_scores.append(score)

        officer_variations.append({
            "declaration_no": declaration_no,
            "record_id_1": group.iloc[i]["id"],
            "record_id_2": group.iloc[j]["id"],
            "officer_name_1": names[i],
            "officer_name_2": names[j],
            "similarity_percentage": round(score, 2),
            "suggested_review_name": names[i],
            "recommendation": (
                "Possible spelling variation - verify original source"
                if score >= OFFICER_SIMILARITY_THRESHOLD
                else "Manual review required"
            )
        })

    # Classification
    if exact_duplicate:

        classification = "Exact Duplicate"

        details = (
            "All fields are identical except the database ID."
        )

        severity = "High"

    elif same_non_name_fields:

        # Only officer name differs
        minimum_similarity = (
            min(pair_scores)
            if pair_scores
            else 0
        )

        if minimum_similarity >= OFFICER_SIMILARITY_THRESHOLD:

            classification = "Officer Name Variation"

            details = (
                "All non-name fields are identical. "
                "Officer names show possible spelling variations."
            )

        else:

            classification = "Officer Name Needs Review"

            details = (
                "All non-name fields are identical, "
                "but officer name similarity is below the threshold."
            )

        severity = "Review"

    else:

        classification = "Actual Data Conflict"

        details = (
            "The same declaration number has differences "
            "in fields other than officer_name."
        )

        severity = "Review"

    duplicate_groups.append({

        "declaration_no": declaration_no,

        "records_count": len(group),

        "record_ids": ", ".join(
            group["id"].astype(str).tolist()
        ),

        "shipment_ids": ", ".join(
            group["shipment_id"].astype(str).tolist()
        ),

        "classification": classification,

        "details": details
    })

    # Add issue for each affected record
    for _, row in group.iterrows():

        duplicate_issue_rows.append({

            "record_type": "Customs Declaration",

            "record_id": row["id"],

            "declaration_no": declaration_no,

            "shipment_id": row["shipment_id"],

            "issue_type": classification,

            "severity": severity,

            "details": details
        })


duplicate_groups_df = pd.DataFrame(
    duplicate_groups
)

officer_variations_df = pd.DataFrame(
    officer_variations
)


# Add duplicate issues to the main issue list
issues.extend(duplicate_issue_rows)


# =========================================================
# 10. HS CODE VALIDATION
# =========================================================

print("Checking HS codes...")

valid_hs = data["hs_code_clean"].str.fullmatch(
    r"\d{8}",
    na=False
)

add_issue(
    ~valid_hs,
    "Invalid HS Code Length or Format",
    "High",
    "HS code must contain exactly 8 digits."
)

hs_mismatch = (
    data["hs_code_clean"].notna()
    & data["product_hs_clean"].notna()
    & data["hs_code_clean"].ne(
        data["product_hs_clean"]
    )
)

add_issue(
    hs_mismatch,
    "HS Code Does Not Match Product",
    "Review",
    lambda row: (
        f"Declaration HS: {row['hs_code']} | "
        f"Product HS: {row['product_hs_code']}"
    )
)


# =========================================================
# 11. FOREIGN KEY VALIDATION
# =========================================================

print("Checking shipment and product references...")

valid_shipment_ids = set(
    shipments["id"]
)

valid_product_ids = set(
    products["id"]
)

invalid_shipment = ~data[
    "shipment_id"
].isin(valid_shipment_ids)

add_issue(
    invalid_shipment,
    "Invalid Shipment Reference",
    "High",
    "Shipment ID does not exist in shipments table."
)

invalid_product = (
    data["product_id"].notna()
    & ~data["product_id"].isin(valid_product_ids)
)

add_issue(
    invalid_product,
    "Invalid Product Reference",
    "High",
    "Product ID does not exist in products table."
)


# =========================================================
# 12. FINANCIAL VALIDATION
# =========================================================

print("Checking financial values...")

negative_declared_value = (
    data["declared_value"] < 0
)

add_issue(
    negative_declared_value,
    "Negative Declared Value",
    "High",
    "Declared value cannot be negative."
)

negative_duty = (
    data["duty_amount"] < 0
)

add_issue(
    negative_duty,
    "Negative Customs Duty",
    "High",
    "Duty amount cannot be negative."
)

zero_declared_value = (
    data["declared_value"] == 0
)

add_issue(
    zero_declared_value,
    "Zero Declared Value",
    "High",
    "Declared value is zero."
)

zero_duty = (
    data["duty_amount"] == 0
)

add_issue(
    zero_duty,
    "Zero Customs Duty",
    "Review",
    "Zero duty may indicate exemption or require verification."
)


# =========================================================
# 13. DATE VALIDATION
# =========================================================

print("Checking release dates...")

invalid_release_date = (
    data["release_date"].isna()
)

add_issue(
    invalid_release_date,
    "Invalid Release Date",
    "High",
    "Release date is missing or cannot be parsed."
)

release_before_ship = (
    data["release_date"].notna()
    & data["ship_date"].notna()
    & (
        data["release_date"]
        < data["ship_date"]
    )
)

add_issue(
    release_before_ship,
    "Release Before Shipment",
    "Review",
    "Release date is earlier than shipment date."
)

# Export release after arrival is a review case,
# not a confirmed error.

export_after_arrival = (
    data["shipment_type"].eq("تصدير")
    & data["release_date"].notna()
    & data["arrival_date"].notna()
    & (
        data["release_date"]
        > data["arrival_date"]
    )
)

add_issue(
    export_after_arrival,
    "Export Release After Arrival",
    "Review",
    "Verify export release date and date definitions."
)


# =========================================================
# 14. CREATE MAIN ISSUE DATAFRAME
# =========================================================

issues_df = pd.DataFrame(issues)

issue_columns = [
    "record_type",
    "record_id",
    "declaration_no",
    "shipment_id",
    "issue_type",
    "severity",
    "details"
]

if issues_df.empty:

    issues_df = pd.DataFrame(
        columns=issue_columns
    )


# =========================================================
# 15. DUPLICATE CLASSIFICATION SUMMARY
# =========================================================

if not duplicate_groups_df.empty:

    duplicate_classification_summary = (
        duplicate_groups_df
        .groupby("classification")
        .agg(
            duplicate_groups=(
                "declaration_no",
                "count"
            ),
            affected_records=(
                "records_count",
                "sum"
            )
        )
        .reset_index()
    )

else:

    duplicate_classification_summary = pd.DataFrame(
        columns=[
            "classification",
            "duplicate_groups",
            "affected_records"
        ]
    )


# =========================================================
# 16. ISSUE SUMMARY
# =========================================================

print("\n" + "=" * 65)
print("CUSTOMS QUALITY RESULTS")
print("=" * 65)

total_records = len(declarations)

unique_affected = (
    issues_df["record_id"].nunique()
    if not issues_df.empty
    else 0
)

exact_groups_count = (
    (duplicate_groups_df["classification"] == "Exact Duplicate").sum()
    if not duplicate_groups_df.empty
    else 0
)

officer_variation_count = (
    (duplicate_groups_df["classification"] == "Officer Name Variation").sum()
    if not duplicate_groups_df.empty
    else 0
)

officer_review_count = (
    (duplicate_groups_df["classification"] == "Officer Name Needs Review").sum()
    if not duplicate_groups_df.empty
    else 0
)

actual_conflict_count = (
    (duplicate_groups_df["classification"] == "Actual Data Conflict").sum()
    if not duplicate_groups_df.empty
    else 0
)

print("Total declarations:", total_records)

print(
    "Invalid HS codes:",
    int((~valid_hs).sum())
)

print(
    "HS mismatches:",
    int(hs_mismatch.sum())
)

print(
    "Duplicate declaration groups:",
    len(duplicate_groups_df)
)

print(
    "Exact duplicate groups:",
    exact_groups_count
)

print(
    "Officer name variation groups:",
    officer_variation_count
)

print(
    "Officer name review groups:",
    officer_review_count
)

print(
    "Actual data conflict groups:",
    actual_conflict_count
)

print(
    "Zero duty records:",
    int(zero_duty.sum())
)

print(
    "Release before shipment:",
    int(release_before_ship.sum())
)

print(
    "Export release after arrival:",
    int(export_after_arrival.sum())
)

print(
    "Unique affected declarations:",
    unique_affected
)


# =========================================================
# 17. ISSUE SUMMARY TABLE
# =========================================================

if not issues_df.empty:

    summary = (
        issues_df.groupby(
            ["issue_type", "severity"]
        )
        .agg(
            affected_records=(
                "record_id",
                "nunique"
            ),
            issue_instances=(
                "record_id",
                "size"
            )
        )
        .reset_index()
        .sort_values(
            "affected_records",
            ascending=False
        )
    )

else:

    summary = pd.DataFrame(
        columns=[
            "issue_type",
            "severity",
            "affected_records",
            "issue_instances"
        ]
    )


print("\n--- ISSUE SUMMARY ---")

if not summary.empty:
    print(summary.to_string(index=False))
else:
    print("No issues detected.")


# =========================================================
# 18. HS MISMATCH REPORT
# =========================================================

hs_report = data.loc[
    hs_mismatch,
    [
        "id",
        "declaration_no",
        "shipment_id",
        "shipment_type",
        "hs_code",
        "product_hs_code"
    ]
].copy()

hs_report.rename(
    columns={
        "id": "declaration_id"
    },
    inplace=True
)


# =========================================================
# 19. INVALID HS REPORT
# =========================================================

invalid_hs_report = data.loc[
    ~valid_hs,
    [
        "id",
        "declaration_no",
        "shipment_id",
        "hs_code"
    ]
].copy()

invalid_hs_report.rename(
    columns={
        "id": "declaration_id"
    },
    inplace=True
)


# =========================================================
# 20. DATE REVIEW REPORT
# =========================================================

date_review_mask = (
    release_before_ship
    | export_after_arrival
)

date_report = data.loc[
    date_review_mask,
    [
        "id",
        "declaration_no",
        "shipment_id",
        "shipment_type",
        "release_date",
        "ship_date",
        "arrival_date"
    ]
].copy()

date_report.rename(
    columns={
        "id": "declaration_id"
    },
    inplace=True
)


# =========================================================
# 21. FINANCIAL REVIEW REPORT
# =========================================================

financial_review_mask = (
    zero_duty
    | negative_duty
    | negative_declared_value
    | zero_declared_value
)

financial_report = data.loc[
    financial_review_mask,
    [
        "id",
        "declaration_no",
        "shipment_id",
        "declared_value",
        "duty_amount",
        "shipment_type"
    ]
].copy()

financial_report.rename(
    columns={
        "id": "declaration_id"
    },
    inplace=True
)


# =========================================================
# 22. EXPORT EXCEL REPORT
# =========================================================

print("\nExporting Excel report...")

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:

    summary.to_excel(
        writer,
        sheet_name="Issue Summary",
        index=False
    )

    issues_df.to_excel(
        writer,
        sheet_name="All Issues",
        index=False
    )

    duplicate_groups_df.to_excel(
        writer,
        sheet_name="Duplicate Declarations",
        index=False
    )

    duplicate_classification_summary.to_excel(
        writer,
        sheet_name="Duplicate Summary",
        index=False
    )

    officer_variations_df.to_excel(
        writer,
        sheet_name="Officer Name Variations",
        index=False
    )

    hs_report.to_excel(
        writer,
        sheet_name="HS Mismatches",
        index=False
    )

    invalid_hs_report.to_excel(
        writer,
        sheet_name="Invalid HS Codes",
        index=False
    )

    date_report.to_excel(
        writer,
        sheet_name="Date Review",
        index=False
    )

    financial_report.to_excel(
        writer,
        sheet_name="Financial Review",
        index=False
    )

    declarations.to_excel(
        writer,
        sheet_name="Original Data Snapshot",
        index=False
    )


# =========================================================
# 23. FINAL RESULT
# =========================================================

print("\n" + "=" * 65)
print("CUSTOMS ANALYSIS COMPLETED")
print("=" * 65)

print("\nDuplicate classification:")
print(
    duplicate_classification_summary.to_string(
        index=False
    )
)

print("\nExcel report saved at:")
print(OUTPUT_FILE)

print("\nOriginal database was NOT modified.")


