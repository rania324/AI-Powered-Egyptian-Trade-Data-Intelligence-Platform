
import pandas as pd
from database import get_tables, load_table


def detect_exact_duplicates():

    results = []

    for table_name in get_tables():

        df = load_table(table_name)

        if "id" in df.columns:
            comparison_df = df.drop(columns=["id"])
        else:
            comparison_df = df.copy()

        duplicate_mask = comparison_df.duplicated(
            keep="first"
        )

        duplicate_count = int(duplicate_mask.sum())

        results.append({
            "table": table_name,
            "total_records": len(df),
            "duplicate_count": duplicate_count,
            "duplicate_percentage": round(
                duplicate_count / len(df) * 100, 2
            ) if len(df) > 0 else 0
        })

    return pd.DataFrame(results)


def show_duplicate_examples(table_name, limit=10):

    df = load_table(table_name)

    comparison_df = (
        df.drop(columns=["id"])
        if "id" in df.columns
        else df.copy()
    )

    duplicate_mask = comparison_df.duplicated(
        keep=False
    )

    duplicates = df[duplicate_mask].sort_values(
        by=list(df.columns)
    )

    print(f"\nDuplicate examples in {table_name}:\n")

    if duplicates.empty:
        print("No exact duplicates found!")
    else:
        print(duplicates.head(limit).to_string(index=False))


if __name__ == "__main__":

    report = detect_exact_duplicates()

    print("\n========== EXACT DUPLICATES REPORT ==========\n")
    print(report.to_string(index=False))

    print("\nTotal exact duplicates:",
          int(report["duplicate_count"].sum()))

    for _, row in report.iterrows():

        if row["duplicate_count"] > 0:
            show_duplicate_examples(
                row["table"],
                limit=10
            )
