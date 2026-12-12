
import sys
from pathlib import Path
import pandas as pd

# ======================================
# Project setup
# ======================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


# ======================================
# Shipment Quality Analysis
# ======================================

def analyze_shipments():

    print("Loading shipment data...")

    df = load_table("shipments").copy()

    # ==================================
    # Convert date columns
    # ==================================

    df["ship_date"] = pd.to_datetime(
        df["ship_date"],
        errors="coerce"
    )

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"],
        errors="coerce"
    )

    issues = []

    # ==================================
    # Helper function
    # ==================================

    def add_issue(
        mask,
        issue_type,
        column,
        description="Requires review."
    ):

        mask = pd.Series(
            mask,
            index=df.index
        ).fillna(False).astype(bool)

        rows = df.loc[mask].copy()

        for _, row in rows.iterrows():

            issues.append({
                "shipment_id": row["id"],
                "shipment_no": row["shipment_no"],
                "shipment_type": row["shipment_type"],
                "issue_type": issue_type,
                "column": column,
                "value": str(row[column]),
                "description": description
            })

    # ==================================
    # 1. Negative values
    # ==================================

    numeric_columns = [
        "quantity",
        "unit_price_usd",
        "weight_kg"
    ]

    for column in numeric_columns:

        add_issue(
            df[column] < 0,
            "Negative value",
            column,
            f"{column} cannot be negative."
        )

    # ==================================
    # 2. Zero values
    # ==================================

    for column in numeric_columns:

        add_issue(
            df[column] == 0,
            "Zero value",
            column,
            f"{column} is zero and requires review."
        )

    # ==================================
    # 3. Invalid or missing dates
    # ==================================

    add_issue(
        df["ship_date"].isna(),
        "Invalid date",
        "ship_date",
        "Missing or invalid shipment date."
    )

    add_issue(
        df["arrival_date"].isna(),
        "Invalid date",
        "arrival_date",
        "Missing or invalid arrival date."
    )

    # ==================================
    # 4. Arrival before shipment
    # ==================================

    add_issue(
        df["arrival_date"] < df["ship_date"],
        "Date logic error",
        "arrival_date",
        "Arrival date is earlier than shipment date."
    )

    # ==================================
    # 5. Future dates
    # ==================================

    today = pd.Timestamp.today().normalize()

    add_issue(
        df["ship_date"] > today,
        "Future date",
        "ship_date",
        "Shipment date is in the future and requires review."
    )

    add_issue(
        df["arrival_date"] > today,
        "Future date",
        "arrival_date",
        "Arrival date is in the future and requires review."
    )

    # ==================================
    # 6. Shipment type validation
    # ==================================

    valid_types = [
        "استيراد",
        "تصدير"
    ]

    add_issue(
        ~df["shipment_type"].isin(valid_types),
        "Invalid shipment type",
        "shipment_type",
        "Shipment type is not recognized."
    )

    # ==================================
    # 7. Country logic
    # ==================================

    # Import destination should be Egypt
    add_issue(
        (df["shipment_type"] == "استيراد")
        & (df["destination_country"] != "مصر"),
        "Country logic",
        "destination_country",
        "Import shipment destination is not Egypt."
    )

    # Export origin should be Egypt
    add_issue(
        (df["shipment_type"] == "تصدير")
        & (df["origin_country"] != "مصر"),
        "Country logic",
        "origin_country",
        "Export shipment origin is not Egypt."
    )

    # ==================================
    # 8. Missing supplier in imports
    # ==================================

    add_issue(
        (df["shipment_type"] == "استيراد")
        & (df["supplier_id"].isna()),
        "Missing required relation",
        "supplier_id",
        "Import shipment has no supplier."
    )

    # ==================================
    # 9. Duplicate shipment numbers
    # ==================================

    duplicate_numbers = df["shipment_no"].duplicated(
        keep=False
    )

    add_issue(
        duplicate_numbers,
        "Duplicate shipment number",
        "shipment_no",
        "Shipment number appears more than once."
    )

    # ==================================
    # 10. Shipment number format
    # ==================================

    valid_pattern = r"^SH-\d{4}-\d{6}$"

    valid_shipment_numbers = (
        df["shipment_no"]
        .astype("string")
        .str.match(valid_pattern, na=False)
    )

    add_issue(
        ~valid_shipment_numbers,
        "Invalid shipment number format",
        "shipment_no",
        "Expected format: SH-YYYY-NNNNNN."
    )

    # ==================================
    # 11. Foreign key validation
    # ==================================

    relations = {
        "customer_id": "customers",
        "supplier_id": "suppliers",
        "product_id": "products",
        "port_id": "ports",
        "employee_id": "employees"
    }

    for column, table_name in relations.items():

        reference_df = load_table(table_name)

        valid_ids = set(
            reference_df["id"].dropna()
        )

        invalid_relation = (
            df[column].notna()
            & ~df[column].isin(valid_ids)
        )

        add_issue(
            invalid_relation,
            "Invalid foreign key",
            column,
            f"{column} does not reference an existing {table_name} record."
        )

    # ==================================
    # 12. Estimated shipment value
    # ==================================

    df["estimated_value_usd"] = (
        df["quantity"] * df["unit_price_usd"]
    )

    # ==================================
    # 13. Prepare issue report
    # ==================================

    issues_df = pd.DataFrame(issues)

    if issues_df.empty:

        summary_df = pd.DataFrame(
            columns=[
                "issue_type",
                "affected_records"
            ]
        )

    else:

        summary_df = (
            issues_df
            .groupby("issue_type")
            .size()
            .reset_index(
                name="affected_records"
            )
            .sort_values(
                "affected_records",
                ascending=False
            )
        )

    # ==================================
    # 14. Calculate issue statistics
    # ==================================

    total_shipments = len(df)

    affected_shipments = (
        issues_df["shipment_id"].nunique()
        if not issues_df.empty
        else 0
    )

    affected_percentage = (
        affected_shipments / total_shipments * 100
        if total_shipments > 0
        else 0
    )

    statistics_df = pd.DataFrame([
        {
            "Metric": "Total shipments",
            "Value": total_shipments
        },
        {
            "Metric": "Affected shipments",
            "Value": affected_shipments
        },
        {
            "Metric": "Total issue instances",
            "Value": len(issues_df)
        },
        {
            "Metric": "Affected shipments percentage",
            "Value": round(affected_percentage, 2)
        }
    ])

    # ==================================
    # 15. Export Excel report
    # ==================================

    output_file = (
        PROJECT_ROOT / "shipment_quality_report.xlsx"
    )

    with pd.ExcelWriter(
        output_file,
        engine="openpyxl"
    ) as writer:

        statistics_df.to_excel(
            writer,
            sheet_name="Statistics",
            index=False
        )

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        issues_df.to_excel(
            writer,
            sheet_name="Detected Issues",
            index=False
        )

        df.to_excel(
            writer,
            sheet_name="Shipment Data",
            index=False
        )

    # ==================================
    # 16. Display results
    # ==================================

    print("\nAnalysis completed!")

    print(
        "Total shipments:",
        total_shipments
    )

    print(
        "Affected shipments:",
        affected_shipments
    )

    print(
        "Total issue instances:",
        len(issues_df)
    )

    print(
        "Affected shipments percentage:",
        f"{affected_percentage:.2f}%"
    )

    print("\nIssue summary:")

    if summary_df.empty:
        print("No issues detected.")

    else:
        print(
            summary_df.to_string(index=False)
        )

    print("\nReport saved to:")
    print(output_file)

    return issues_df, summary_df


# ======================================
# Run analysis
# ======================================

if __name__ == "__main__":

    analyze_shipments()
