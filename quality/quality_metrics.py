
import pandas as pd
from pathlib import Path


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "overall_quality_report.xlsx"
OUTPUT_FILE = PROJECT_ROOT / "quality_metrics_report.xlsx"

HIGH_SEVERITY = ["HIGH", "CRITICAL"]
REVIEW_SEVERITY = ["REVIEW", "MEDIUM", "LOW"]


# =========================================================
# 2. LOAD SOURCE REPORT
# =========================================================

def load_source_report():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Report not found: {INPUT_FILE}"
        )

    profile = pd.read_excel(
        INPUT_FILE,
        sheet_name="Database Profile"
    )

    findings = pd.read_excel(
        INPUT_FILE,
        sheet_name="Combined Record Findings"
    )

    required_profile = {
        "table",
        "total_records"
    }

    required_findings = {
        "table",
        "record_id",
        "severity",
        "column",
        "issue_type"
    }

    if not required_profile.issubset(profile.columns):
        raise ValueError(
            "Database Profile is missing required columns."
        )

    if not required_findings.issubset(findings.columns):
        raise ValueError(
            "Combined Record Findings is missing required columns."
        )

    return profile, findings


# =========================================================
# 3. CLEAN FINDINGS
# =========================================================

def prepare_findings(findings):

    df = findings.copy()

    df["table"] = (
        df["table"]
        .astype(str)
        .str.strip()
    )

    df["record_id"] = (
        df["record_id"]
        .astype(str)
        .str.strip()
    )

    df["severity_normalized"] = (
        df["severity"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["column"] = (
        df["column"]
        .fillna("Unspecified")
        .astype(str)
        .str.strip()
    )

    df = df[
        ~df["record_id"].isin([
            "",
            "nan",
            "None",
            "<NA>"
        ])
    ].copy()

    return df


# =========================================================
# 4. TABLE QUALITY SCORE
# =========================================================

def calculate_table_quality(profile, findings):

    results = []

    for _, row in profile.iterrows():

        table = row["table"]

        total_records = int(
            row["total_records"]
        )

        table_findings = findings[
            findings["table"] == table
        ].copy()

        high_findings = table_findings[
            table_findings["severity_normalized"].isin(
                HIGH_SEVERITY
            )
        ]

        review_findings = table_findings[
            table_findings["severity_normalized"].isin(
                REVIEW_SEVERITY
            )
        ]

        # Unique records, not issue instances.
        high_affected = (
            high_findings["record_id"].nunique()
        )

        review_affected = (
            review_findings["record_id"].nunique()
        )

        total_flagged = (
            table_findings["record_id"].nunique()
        )

        if table_findings.empty:

            score = None
            evaluation_status = "Not Evaluated"
            coverage = "No detailed record findings"

        else:

            score = round(
                max(
                    0,
                    100 * (
                        1 - high_affected / total_records
                    )
                ),
                2
            ) if total_records else None

            evaluation_status = "Evaluated - High severity only"
            coverage = "Detailed findings available"

        results.append({

            "table": table,

            "total_records": total_records,

            "unique_high_affected_records": high_affected,

            "high_affected_percentage": round(
                high_affected / total_records * 100,
                2
            ) if total_records else 0,

            "unique_review_affected_records": review_affected,

            "all_unique_flagged_records": total_flagged,

            "data_quality_score": score,

            "evaluation_status": evaluation_status,

            "coverage": coverage

        })

    return pd.DataFrame(results)


# =========================================================
# 5. OVERALL QUALITY SCORE
# =========================================================

def calculate_overall_score(table_scores):

    evaluated = table_scores[
        table_scores["data_quality_score"].notna()
    ].copy()

    total_records = int(
        evaluated["total_records"].sum()
    )

    total_high_affected = int(
        evaluated["unique_high_affected_records"].sum()
    )

    total_database_records = int(
        table_scores["total_records"].sum()
    )

    if total_records == 0:

        overall_score = None

    else:

        overall_score = round(
            max(
                0,
                100 * (
                    1 - total_high_affected / total_records
                )
            ),
            2
        )

    coverage_percentage = round(
        total_records / total_database_records * 100,
        2
    ) if total_database_records else 0

    result = pd.DataFrame([{

        "overall_quality_score": overall_score,

        "evaluated_records": total_records,

        "total_database_records": total_database_records,

        "unique_high_affected_records": total_high_affected,

        "evaluation_coverage_percentage": coverage_percentage,

        "evaluated_tables": len(evaluated),

        "total_tables": len(table_scores),

        "score_method": (
            "100 * (1 - unique High-severity affected records "
            "/ evaluated records)"
        ),

        "review_policy": (
            "Review findings are reported separately "
            "and are not deducted from the score."
        ),

        "limitations": (
            "The score reflects currently available record-level "
            "High-severity findings only. It excludes Review findings, "
            "conditional missing values, and tables without detailed "
            "record-level coverage."
        )

    }])

    return result


# =========================================================
# 6. TOP 10 ERROR COLUMNS
# =========================================================

def calculate_top_error_columns(findings):

    df = findings.copy()

    df = df[
        df["column"].notna()
        & (df["column"] != "")
        & (df["column"] != "Unspecified")
    ].copy()

    if df.empty:

        return pd.DataFrame()

    grouped = (
        df.groupby(
            ["table", "column"],
            as_index=False
        )
        .agg(
            unique_affected_records=(
                "record_id",
                "nunique"
            ),

            issue_instances=(
                "issue_type",
                "count"
            )
        )
    )

    high_counts = (
        df[
            df["severity_normalized"].isin(
                HIGH_SEVERITY
            )
        ]
        .groupby(
            ["table", "column"]
        )["record_id"]
        .nunique()
        .rename("high_affected_records")
    )

    review_counts = (
        df[
            df["severity_normalized"].isin(
                REVIEW_SEVERITY
            )
        ]
        .groupby(
            ["table", "column"]
        )["record_id"]
        .nunique()
        .rename("review_affected_records")
    )

    grouped = grouped.merge(
        high_counts,
        on=["table", "column"],
        how="left"
    )

    grouped = grouped.merge(
        review_counts,
        on=["table", "column"],
        how="left"
    )

    grouped[
        "high_affected_records"
    ] = grouped[
        "high_affected_records"
    ].fillna(0).astype(int)

    grouped[
        "review_affected_records"
    ] = grouped[
        "review_affected_records"
    ].fillna(0).astype(int)

    grouped = grouped.sort_values(
        [
            "high_affected_records",
            "unique_affected_records",
            "issue_instances"
        ],
        ascending=False
    )

    grouped.insert(
        0,
        "rank",
        range(1, len(grouped) + 1)
    )

    return grouped.head(10)


# =========================================================
# 7. ISSUE TYPE BREAKDOWN BY COLUMN
# =========================================================

def create_column_issue_breakdown(findings):

    df = findings.copy()

    df = df[
        df["column"].notna()
        & (df["column"] != "")
    ].copy()

    if df.empty:
        return pd.DataFrame()

    result = (
        df.groupby(
            [
                "table",
                "column",
                "issue_type",
                "severity_normalized"
            ],
            as_index=False
        )
        .agg(
            unique_affected_records=(
                "record_id",
                "nunique"
            ),

            issue_instances=(
                "record_id",
                "count"
            )
        )
    )

    return result


# =========================================================
# 8. EXPORT REPORT
# =========================================================

def export_results(
    overall_score,
    table_scores,
    top_columns,
    column_breakdown
):

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        overall_score.to_excel(
            writer,
            sheet_name="Overall Score",
            index=False
        )

        table_scores.to_excel(
            writer,
            sheet_name="Table Quality Scores",
            index=False
        )

        top_columns.to_excel(
            writer,
            sheet_name="Top 10 Error Columns",
            index=False
        )

        column_breakdown.to_excel(
            writer,
            sheet_name="Column Issue Breakdown",
            index=False
        )

    print(
        "\nQuality metrics report saved successfully:"
    )

    print(OUTPUT_FILE)


# =========================================================
# 9. MAIN
# =========================================================

def main():

    print("=" * 70)
    print("EGYPT TRADE - DATA QUALITY METRICS")
    print("=" * 70)

    profile, findings = load_source_report()

    findings = prepare_findings(
        findings
    )

    table_scores = calculate_table_quality(
        profile,
        findings
    )

    overall_score = calculate_overall_score(
        table_scores
    )

    top_columns = calculate_top_error_columns(
        findings
    )

    column_breakdown = create_column_issue_breakdown(
        findings
    )

    export_results(
        overall_score,
        table_scores,
        top_columns,
        column_breakdown
    )

    print("\nOVERALL QUALITY SCORE")
    print("-" * 70)

    print(
        overall_score.to_string(index=False)
    )

    print("\nQUALITY SCORE BY TABLE")
    print("-" * 70)

    print(
        table_scores.to_string(index=False)
    )

    print("\nTOP 10 ERROR COLUMNS")
    print("-" * 70)

    if not top_columns.empty:

        print(
            top_columns.to_string(index=False)
        )

    else:

        print("No column-level findings available.")

    print("\nAnalysis completed.")
    print(
        "Original MySQL database was NOT modified."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

