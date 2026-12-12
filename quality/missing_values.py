

import pandas as pd
from database import get_tables, load_table


def detect_missing_values():

    results = []

    for table_name in get_tables():

        df = load_table(table_name)

        for column in df.columns:

            missing_count = int(df[column].isna().sum())

            if missing_count > 0:

                results.append({
                    "table": table_name,
                    "column": column,
                    "missing_count": missing_count,
                    "missing_percentage": round(
                        missing_count / len(df) * 100, 2
                    )
                })

    return pd.DataFrame(results)


def analyze_missing_by_category():

    df = load_table("shipments")

    df["supplier_id_missing"] = df["supplier_id"].isna()

    analysis = df.groupby(
        "shipment_type",
        dropna=False
    ).agg(
        total_shipments=("id", "count"),
        missing_supplier=("supplier_id_missing", "sum")
    ).reset_index()

    analysis["missing_percentage"] = (
        analysis["missing_supplier"]
        / analysis["total_shipments"] * 100
    ).round(2)

    print("\n========== MISSING SUPPLIER ANALYSIS ==========\n")
    print(analysis.to_string(index=False))


def show_missing_examples(table_name, column_name, limit=10):

    df = load_table(table_name)

    missing_rows = df[df[column_name].isna()]

    print(f"\nMissing examples in {table_name}.{column_name}:\n")

    print(missing_rows.head(limit).to_string(index=False))


if __name__ == "__main__":

    report = detect_missing_values()

    print("\n========== MISSING VALUES REPORT ==========\n")

    if report.empty:
        print("No missing values detected!")

    else:
        print(report.to_string(index=False))

        print("\nTotal missing values:",
              int(report["missing_count"].sum()))

        analyze_missing_by_category()

        show_missing_examples(
            "shipments",
            "supplier_id",
            10
        )
