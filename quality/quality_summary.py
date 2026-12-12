
import sys
from pathlib import Path

import pandas as pd

# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table

OUTPUT_FILE = PROJECT_ROOT / "overall_quality_report.xlsx"

TABLES = [
    "ports",
    "employees",
    "customers",
    "suppliers",
    "products",
    "shipments",
    "invoices",
    "payments",
    "customs_declarations",
]


# =========================================================
# 2. QUALITY SUMMARY CONFIGURATION
# =========================================================

REPORT_CONFIG = [
    {
        "table": "customers",
        "file": "customer_quality_report.xlsx",
        "sheet": "Issue Summary",
    },
    {
        "table": "employees",
        "file": "employee_quality_report.xlsx",
        "sheet": "Issue Summary",
    },
    {
        "table": "suppliers",
        "file": "supplier_quality_report.xlsx",
        "sheet": "Issue Summary",
    },
    {
        "table": "products",
        "file": "product_quality_report.xlsx",
        "sheet": "Issue Summary",
    },
    {
        "table": "shipments",
        "file": "shipment_quality_report.xlsx",
        "sheet": "Summary",
    },
    {
        "table": "invoices",
        "file": "invoice_quality_report_v2.xlsx",
        "sheet": "Issue Summary",
    },
    {
        "table": "payments",
        "file": "payment_quality_report.xlsx",
        "sheet": "Issue Summary",
    },
    {
        "table": "customs_declarations",
        "file": "customs_quality_report.xlsx",
        "sheet": "Issue Summary",
    },
]


# =========================================================
# 3. DETAILED FINDINGS CONFIGURATION
# =========================================================

DETAIL_CONFIG = [
    {
        "table": "customers",
        "file": "customer_quality_report.xlsx",
        "sheet": "Detailed Findings",
        "id_column": "record_id",
    },
    {
        "table": "employees",
        "file": "employee_quality_report.xlsx",
        "sheet": "Detailed Findings",
        "id_column": "employee_id",
    },
    {
        "table": "suppliers",
        "file": "supplier_quality_report.xlsx",
        "sheet": "Detailed Findings",
        "id_column": "supplier_id",
    },
    {
        "table": "products",
        "file": "product_quality_report.xlsx",
        "sheet": "Detailed Findings",
        "id_column": "product_id",
    },
    {
        "table": "shipments",
        "file": "shipment_quality_report.xlsx",
        "sheet": "Detected Issues",
        "id_column": "shipment_id",
    },
    {
        "table": "invoices",
        "file": "invoice_quality_report_v2.xlsx",
        "sheet": "Detailed Findings",
        "id_column": "invoice_id",
    },
    {
        "table": "payments",
        "file": "payment_quality_report.xlsx",
        "sheet": "Detailed Findings",
        "id_column": "record_id",
    },
    {
        "table": "customs_declarations",
        "file": "customs_quality_report.xlsx",
        "sheet": "All Issues",
        "id_column": "record_id",
    },
]


# =========================================================
# 4. NEAR DUPLICATES CONFIGURATION
# =========================================================

NEAR_DUPLICATE_CONFIG = [
    {
        "table": "customers",
        "file": "near_duplicates_customers_report.xlsx",
        "sheet": "Sheet1",
        "id1": "record_1_id",
        "id2": "record_2_id",
    },
    {
        "table": "employees",
        "file": "employee_duplicates_report.xlsx",
        "sheet": "Sheet1",
        "id1": "record_1_id",
        "id2": "record_2_id",
    },
    {
        "table": "suppliers",
        "file": "supplier_duplicates_report.xlsx",
        "sheet": "Supplier Candidates",
        "id1": "supplier_id_1",
        "id2": "supplier_id_2",
    },
    {
        "table": "products",
        "file": "product_duplicates_report.xlsx",
        "sheet": "Duplicate Candidates",
        "id1": "product_id_1",
        "id2": "product_id_2",
    },
]


SHIPMENT_SEVERITY = {
    "Negative value": "High",
    "Date logic error": "Review",
    "Duplicate shipment number": "Review",
    "Country logic": "Review",
}


# =========================================================
# 5. GENERAL HELPER FUNCTIONS
# =========================================================

def read_report(file_name, sheet_name):

    path = PROJECT_ROOT / file_name

    if not path.exists():
        print(f"WARNING: Report not found: {file_name}")
        return pd.DataFrame()

    try:
        return pd.read_excel(
            path,
            sheet_name=sheet_name
        )

    except Exception as exc:
        print(
            f"WARNING: Could not read "
            f"{file_name} / {sheet_name}: {exc}"
        )

        return pd.DataFrame()


def clean_ids(series):

    return (
        series
        .dropna()
        .astype(str)
        .str.strip()
        .replace({
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
            "<NA>": pd.NA,
        })
        .dropna()
    )


def normalize_severity(series):

    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
    )


# =========================================================
# 6. LOAD DATABASE TABLES
# =========================================================

def load_database_tables():

    data = {}

    print("\nLoading database tables...")

    for table in TABLES:

        df = load_table(table)

        if df is None:
            raise ValueError(
                f"Could not load table: {table}"
            )

        data[table] = df

        print(
            f"{table:<25} "
            f"Rows: {len(df):>6} | "
            f"Columns: {len(df.columns):>3}"
        )

    return data


# =========================================================
# 7. DATABASE PROFILE
# =========================================================

def create_database_profile(data):

    rows = []

    for table, df in data.items():

        rows.append({
            "table": table,
            "total_records": len(df),
            "total_columns": len(df.columns),
            "missing_cells": int(
                df.isna().sum().sum()
            ),
            "columns_with_missing_values": int(
                (df.isna().sum() > 0).sum()
            ),
        })

    return pd.DataFrame(rows)


# =========================================================
# 8. EXACT DUPLICATE DETECTION
# =========================================================

def detect_exact_duplicates(data):

    rows = []

    for table, df in data.items():

        cols = [
            column
            for column in df.columns
            if column.lower() != "id"
        ]

        if cols:

            mask_extra = df.duplicated(
                subset=cols,
                keep="first"
            )

            mask_all = df.duplicated(
                subset=cols,
                keep=False
            )

            extra = int(mask_extra.sum())

            groups = int(
                df.loc[mask_all, cols]
                .drop_duplicates()
                .shape[0]
            )

        else:

            extra = 0
            groups = 0

        rows.append({
            "table": table,
            "total_records": len(df),
            "exact_duplicate_extra_records": extra,
            "exact_duplicate_groups": groups,
            "duplicate_percentage": round(
                extra / len(df) * 100,
                2
            ) if len(df) else 0,
        })

    return pd.DataFrame(rows)


# =========================================================
# 9. BUILD ISSUE SUMMARY
# =========================================================

def build_issue_summary():

    frames = []

    for cfg in REPORT_CONFIG:

        source_table = cfg["table"]

        df = read_report(
            cfg["file"],
            cfg["sheet"]
        )

        if df.empty:
            continue

        df = df.copy()

        if "issue_type" not in df.columns:

            print(
                f"WARNING: issue_type missing in "
                f"{cfg['file']}"
            )

            continue

        # Payment report includes invoice and payment issues.
        if (
            source_table == "payments"
            and "record_type" in df.columns
        ):

            record_type = (
                df["record_type"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            df["table"] = record_type.map({
                "invoice": "invoices",
                "payment": "payments",
            })

            df = df[
                df["table"].notna()
            ].copy()

        else:

            df["table"] = source_table

        if "severity" not in df.columns:

            if source_table == "shipments":

                df["severity"] = (
                    df["issue_type"]
                    .map(SHIPMENT_SEVERITY)
                    .fillna("Review")
                )

            else:

                df["severity"] = "Review"

        if "affected_records" not in df.columns:
            df["affected_records"] = 0

        if "issue_instances" not in df.columns:

            df["issue_instances"] = (
                df["affected_records"]
            )

        for column in [
            "affected_records",
            "issue_instances",
        ]:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).fillna(0).astype(int)

        frames.append(
            df[[
                "table",
                "issue_type",
                "severity",
                "affected_records",
                "issue_instances",
            ]]
        )

    columns = [
        "table",
        "issue_type",
        "severity",
        "affected_records",
        "issue_instances",
    ]

    if not frames:

        return pd.DataFrame(
            columns=columns
        )

    return pd.concat(
        frames,
        ignore_index=True
    )


# =========================================================
# 10. BUILD DETAILED RECORD FINDINGS
# =========================================================

def build_all_record_details():

    frames = []

    for cfg in DETAIL_CONFIG:

        table = cfg["table"]

        df = read_report(
            cfg["file"],
            cfg["sheet"]
        )

        if df.empty:
            continue

        id_column = cfg["id_column"]

        required = {
            id_column,
            "issue_type",
        }

        if not required.issubset(df.columns):

            missing = required - set(df.columns)

            print(
                f"WARNING: {cfg['file']} "
                f"missing columns: {sorted(missing)}"
            )

            continue

        d = df.copy()

        d["table"] = table

        d["record_id"] = clean_ids(
            d[id_column]
        )

        if "severity" not in d.columns:

            if table == "shipments":

                d["severity"] = (
                    d["issue_type"]
                    .map(SHIPMENT_SEVERITY)
                    .fillna("Review")
                )

            else:

                d["severity"] = "Review"

        # Payment report contains both invoice and payment records.
        if (
            table == "payments"
            and "record_type" in d.columns
        ):

            record_type = (
                d["record_type"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            d["table"] = record_type.map({
                "invoice": "invoices",
                "payment": "payments",
            })

            d = d[
                d["table"].notna()
            ].copy()

        d["source_report"] = cfg["file"]

        frames.append(d)

    columns = [
        "table",
        "record_id",
        "issue_type",
        "severity",
        "source_report",
    ]

    if not frames:

        return pd.DataFrame(
            columns=columns
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    combined["record_id"] = (
        combined["record_id"]
        .astype(str)
        .str.strip()
    )

    combined = combined[
        ~combined["record_id"].isin([
            "",
            "nan",
            "None",
            "<NA>",
        ])
    ].copy()

    return combined


# =========================================================
# 11. UNIQUE AFFECTED RECORDS
# =========================================================

def create_unique_affected_summary(details):

    columns = [
        "table",
        "unique_affected_records",
        "issue_instances",
        "source_coverage",
    ]

    if details.empty:

        return pd.DataFrame(
            columns=columns
        )

    unique = (
        details[
            ["table", "record_id"]
        ]
        .drop_duplicates()
        .groupby("table")
        .size()
        .rename("unique_affected_records")
    )

    instances = (
        details
        .groupby("table")
        .size()
        .rename("issue_instances")
    )

    result = pd.concat(
        [unique, instances],
        axis=1
    ).reset_index()

    coverage = {
        "customers": "Customer Detailed Findings",
        "employees": "Employee Detailed Findings",
        "suppliers": "Supplier Detailed Findings",
        "products": "Product Detailed Findings",
        "shipments": "Shipment Detected Issues",
        "invoices": "Invoice + Payment Detailed Findings",
        "payments": "Payment Detailed Findings Only",
        "customs_declarations": "Customs All Issues",
    }

    result["source_coverage"] = (
        result["table"]
        .map(coverage)
        .fillna("Partial")
    )

    return result[columns]


# =========================================================
# 12. NEAR DUPLICATE DETAILS
# =========================================================

def build_near_duplicate_details():

    frames = []

    for cfg in NEAR_DUPLICATE_CONFIG:

        df = read_report(
            cfg["file"],
            cfg["sheet"]
        )

        if df.empty:
            continue

        d = df.copy()

        d["table"] = cfg["table"]

        d["record_id_1"] = (
            d[cfg["id1"]]
            if cfg["id1"] in d.columns
            else pd.NA
        )

        d["record_id_2"] = (
            d[cfg["id2"]]
            if cfg["id2"] in d.columns
            else pd.NA
        )

        frames.append(d)

    # Ports were checked separately.
    ports = pd.DataFrame([{
        "table": "ports",
        "record_id_1": pd.NA,
        "record_id_2": pd.NA,
        "verification": (
            "Checked at similarity threshold 85; "
            "no candidate pairs found"
        ),
    }])

    frames.append(ports)

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )


# =========================================================
# 13. NEAR DUPLICATE SUMMARY
# =========================================================

def build_near_duplicate_summary():

    rows = []

    for cfg in NEAR_DUPLICATE_CONFIG:

        df = read_report(
            cfg["file"],
            cfg["sheet"]
        )

        pair_count = len(df)

        if (
            not df.empty
            and cfg["id1"] in df.columns
            and cfg["id2"] in df.columns
        ):

            ids = pd.concat([
                clean_ids(df[cfg["id1"]]),
                clean_ids(df[cfg["id2"]]),
            ]).drop_duplicates()

            unique_ids = len(ids)

        else:

            unique_ids = 0

        rows.append({
            "table": cfg["table"],
            "candidate_pairs": pair_count,
            "unique_records_in_pairs": unique_ids,
            "classification": (
                "Candidates requiring validation"
                if pair_count
                else "No candidates found"
            ),
        })

    rows.append({
        "table": "ports",
        "candidate_pairs": 0,
        "unique_records_in_pairs": 0,
        "classification": (
            "Checked at threshold 85; "
            "no candidates found"
        ),
    })

    return pd.DataFrame(rows)


# =========================================================
# 14. TABLE QUALITY OVERVIEW
# =========================================================

def create_table_quality_overview(
    data,
    duplicate_summary,
    issue_summary,
    unique_summary,
    near_summary,
):

    rows = []

    for table, df in data.items():

        dup = duplicate_summary.loc[
            duplicate_summary["table"] == table,
            "exact_duplicate_extra_records",
        ]

        exact_extra = (
            int(dup.iloc[0])
            if not dup.empty
            else 0
        )

        table_issues = issue_summary[
            issue_summary["table"] == table
        ]

        if not table_issues.empty:

            severity = normalize_severity(
                table_issues["severity"]
            )

            high = int(
                table_issues.loc[
                    severity.isin([
                        "high",
                        "critical",
                    ]),
                    "issue_instances",
                ].sum()
            )

            review = int(
                table_issues.loc[
                    severity.isin([
                        "review",
                        "medium",
                        "low",
                    ]),
                    "issue_instances",
                ].sum()
            )

        else:

            high = 0
            review = 0

        affected = unique_summary[
            unique_summary["table"] == table
        ]

        if not affected.empty:

            unique_count = int(
                affected.iloc[0][
                    "unique_affected_records"
                ]
            )

            coverage = affected.iloc[0][
                "source_coverage"
            ]

            percentage = round(
                unique_count / len(df) * 100,
                2
            ) if len(df) else 0

        else:

            unique_count = pd.NA
            percentage = pd.NA

            coverage = (
                "No detailed record-level report"
            )

        near = near_summary[
            near_summary["table"] == table
        ]

        near_pairs = (
            int(near.iloc[0]["candidate_pairs"])
            if not near.empty
            else 0
        )

        rows.append({
            "table": table,
            "total_records": len(df),
            "exact_duplicate_extra_records": exact_extra,
            "high_issue_instances": high,
            "review_issue_instances": review,
            "total_issue_instances": high + review,
            "unique_affected_records": unique_count,
            "unique_affected_percentage": percentage,
            "near_duplicate_candidate_pairs": near_pairs,
            "record_level_coverage": coverage,
        })

    return pd.DataFrame(rows)


# =========================================================
# 15. SEVERITY SUMMARY
# =========================================================

def create_severity_summary(issue_summary):

    if issue_summary.empty:

        return pd.DataFrame(
            columns=[
                "severity",
                "issue_instances",
            ]
        )

    return (
        issue_summary
        .groupby(
            "severity",
            as_index=False
        )["issue_instances"]
        .sum()
        .sort_values(
            "issue_instances",
            ascending=False
        )
    )


# =========================================================
# 16. ISSUES BY TABLE
# =========================================================

def create_issue_summary_by_table(issue_summary):

    if issue_summary.empty:
        return pd.DataFrame()

    return (
        issue_summary
        .groupby(
            ["table", "severity"],
            as_index=False
        )
        .agg(
            issue_types=("issue_type", "count"),
            issue_instances=("issue_instances", "sum"),
        )
    )


# =========================================================
# 17. EXPORT EXCEL REPORT
# =========================================================

def export_report(output_path, **sheets):

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl"
    ) as writer:

        for sheet_name, df in sheets.items():

            df.to_excel(
                writer,
                sheet_name=sheet_name[:31],
                index=False
            )

    print(
        f"\nExcel report exported successfully: "
        f"{output_path}"
    )


# =========================================================
# 18. MAIN FUNCTION
# =========================================================

def main():

    print("=" * 75)
    print("EGYPT TRADE - OVERALL DATA QUALITY ANALYSIS")
    print("=" * 75)

    # Load database.
    data = load_database_tables()

    total_records = sum(
        len(df)
        for df in data.values()
    )

    total_columns = sum(
        len(df.columns)
        for df in data.values()
    )

    print("\nDATABASE TOTALS")
    print("-" * 75)
    print(f"Tables: {len(data)}")
    print(f"Total records: {total_records}")
    print(f"Total columns: {total_columns}")

    # Database profile.
    print("\nBuilding database profile...")

    profile = create_database_profile(data)

    # Exact duplicates.
    print("Detecting exact duplicates...")

    duplicate_summary = detect_exact_duplicates(
        data
    )

    # Issue summaries.
    print("Collecting issue summaries from all reports...")

    issue_summary = build_issue_summary()

    # Detailed findings.
    print("Collecting detailed record findings...")

    all_details = build_all_record_details()

    # Unique affected records.
    print("Calculating unique affected records...")

    unique_summary = create_unique_affected_summary(
        all_details
    )

    # Near duplicates.
    print("Collecting near duplicate candidates...")

    near_details = build_near_duplicate_details()

    near_summary = build_near_duplicate_summary()

    # Table overview.
    print("Building table quality overview...")

    table_overview = create_table_quality_overview(
        data,
        duplicate_summary,
        issue_summary,
        unique_summary,
        near_summary,
    )

    # Severity.
    severity_summary = create_severity_summary(
        issue_summary
    )

    issue_by_table = create_issue_summary_by_table(
        issue_summary
    )

    # Export.
    print("\nExporting overall report...")

    export_report(
        OUTPUT_FILE,

        **{
            "Database Profile": profile,
            "Exact Duplicates": duplicate_summary,
            "Issue Summary": issue_summary,
            "Near Duplicate Summary": near_summary,
            "Near Duplicate Details": near_details,
            "Table Overview": table_overview,
            "Severity Summary": severity_summary,
            "Issues by Table": issue_by_table,
            "Combined Record Findings": all_details,
            "Unique Affected Records": unique_summary,
        }
    )

    # -----------------------------------------------------
    # Print results
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("TABLE QUALITY OVERVIEW")
    print("=" * 75)

    print(
        table_overview.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("UNIQUE AFFECTED RECORDS")
    print("=" * 75)

    if not unique_summary.empty:

        print(
            unique_summary.to_string(index=False)
        )

    else:

        print("No record-level findings available.")

    print("\n" + "=" * 75)
    print("NEAR DUPLICATE SUMMARY")
    print("=" * 75)

    print(
        near_summary.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("SEVERITY SUMMARY")
    print("=" * 75)

    print(
        severity_summary.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"Total database records: {total_records}")
    print(f"Total database columns: {total_columns}")
    print(f"Total tables: {len(data)}")

    print(f"\nOutput file: {OUTPUT_FILE}")

    print(
        "\nImportant: Review findings are not automatically "
        "confirmed errors."
    )

    print(
        "Original database was NOT modified."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()



  