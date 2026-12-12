
import sys
import re
from pathlib import Path
from itertools import combinations

import pandas as pd
from rapidfuzz import fuzz

# ======================================
# Project setup
# ======================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


# ======================================
# Configuration
# ======================================

OUTPUT_FILE = (
    PROJECT_ROOT / "shipment_duplicates_detailed_report.xlsx"
)

TYPO_SIMILARITY_THRESHOLD = 90


# ======================================
# Arabic text normalization
# ======================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    # Remove Arabic diacritics
    value = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        value
    )

    # Remove Arabic tatweel
    value = value.replace("ـ", "")

    # Normalize Arabic letters
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه"
    }

    for old, new in replacements.items():
        value = value.replace(old, new)

    # Normalize whitespace
    value = re.sub(r"\s+", " ", value)

    return value.strip()


# ======================================
# Similarity calculation
# ======================================

def calculate_description_similarity(value1, value2):

    text1 = normalize_text(value1)
    text2 = normalize_text(value2)

    if not text1 or not text2:
        return 0.0

    return round(
        fuzz.ratio(text1, text2),
        2
    )


# ======================================
# Safe value comparison
# ======================================

def values_equal(value1, value2):

    if pd.isna(value1) and pd.isna(value2):
        return True

    if pd.isna(value1) or pd.isna(value2):
        return False

    return value1 == value2


# ======================================
# Compare two shipment records
# ======================================

def compare_shipment_records(
    row1,
    row2,
    compare_columns
):

    different_columns = []

    for column in compare_columns:

        if not values_equal(
            row1[column],
            row2[column]
        ):

            different_columns.append(column)

    original_description1 = row1["cargo_description"]
    original_description2 = row2["cargo_description"]

    normalized_description1 = normalize_text(
        original_description1
    )

    normalized_description2 = normalize_text(
        original_description2
    )

    description_similarity = (
        calculate_description_similarity(
            original_description1,
            original_description2
        )
    )

    # ==================================
    # Classification
    # ==================================

    if len(different_columns) == 0:

        classification = "Exact Duplicate"

        reason = (
            "All shipment fields are identical "
            "except the internal record ID."
        )

    elif different_columns == ["cargo_description"]:

        if (
            normalized_description1
            == normalized_description2
            and normalized_description1 != ""
        ):

            classification = (
                "Likely Duplicate - "
                "Arabic Normalization Match"
            )

            reason = (
                "Descriptions become identical "
                "after Arabic text normalization."
            )

        elif (
            description_similarity
            >= TYPO_SIMILARITY_THRESHOLD
        ):

            classification = (
                "Likely Duplicate - "
                "Typographical Variation"
            )

            reason = (
                "Only cargo_description differs, "
                "with high similarity after normalization."
            )

        else:

            classification = "Potential Conflict"

            reason = (
                "Only cargo_description differs, "
                "but similarity is below the threshold."
            )

    else:

        classification = "Potential Conflict"

        reason = (
            "Additional shipment fields differ. "
            "Manual investigation is required."
        )

    return {
        "classification": classification,
        "different_columns": different_columns,
        "different_columns_count": len(
            different_columns
        ),
        "description_similarity": description_similarity,
        "normalized_description_1": normalized_description1,
        "normalized_description_2": normalized_description2,
        "reason": reason
    }


# ======================================
# Analyze duplicate shipment numbers
# ======================================

def analyze_shipment_duplicates():

    print("Loading shipment data...")

    df = load_table("shipments").copy()

    print("Total shipments:", len(df))

    required_columns = [
        "id",
        "shipment_no",
        "cargo_description"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    # Find duplicated shipment numbers
    duplicate_mask = (
        df["shipment_no"].notna()
        & df["shipment_no"].duplicated(
            keep=False
        )
    )

    duplicate_records = df.loc[
        duplicate_mask
    ].copy()

    compare_columns = [
        column
        for column in df.columns
        if column != "id"
    ]

    pair_results = []
    group_results = []

    # ==================================
    # Compare records in each group
    # ==================================

    grouped = duplicate_records.groupby(
        "shipment_no",
        sort=False
    )

    for shipment_no, group in grouped:

        group = group.sort_values("id")

        records = group.to_dict("records")

        group_pair_results = []

        for row1, row2 in combinations(
            records,
            2
        ):

            comparison = compare_shipment_records(
                row1,
                row2,
                compare_columns
            )

            result = {
                "shipment_no": shipment_no,
                "shipment_id_1": row1["id"],
                "shipment_id_2": row2["id"],
                "shipment_type_1": row1["shipment_type"],
                "shipment_type_2": row2["shipment_type"],
                "description_1": row1["cargo_description"],
                "description_2": row2["cargo_description"],
                "normalized_description_1": (
                    comparison["normalized_description_1"]
                ),
                "normalized_description_2": (
                    comparison["normalized_description_2"]
                ),
                "description_similarity": (
                    comparison["description_similarity"]
                ),
                "classification": (
                    comparison["classification"]
                ),
                "different_columns_count": (
                    comparison["different_columns_count"]
                ),
                "different_columns": ", ".join(
                    comparison["different_columns"]
                ),
                "reason": comparison["reason"]
            }

            comparison_columns = [
                "customer_id",
                "supplier_id",
                "product_id",
                "port_id",
                "employee_id",
                "quantity",
                "unit_price_usd",
                "weight_kg",
                "ship_date",
                "arrival_date",
                "origin_country",
                "destination_country",
                "status"
            ]

            for column in comparison_columns:

                if column in df.columns:

                    result[f"{column}_1"] = row1[column]
                    result[f"{column}_2"] = row2[column]

            pair_results.append(result)

            group_pair_results.append(result)

        # ==================================
        # Group classification
        # ==================================

        classifications = [
            item["classification"]
            for item in group_pair_results
        ]

        likely_classes = [
            "Exact Duplicate",
            "Likely Duplicate - Arabic Normalization Match",
            "Likely Duplicate - Typographical Variation"
        ]

        if all(
            item == "Exact Duplicate"
            for item in classifications
        ):

            group_classification = "Exact Duplicate Group"

        elif all(
            item in likely_classes
            for item in classifications
        ):

            group_classification = "Likely Duplicate Group"

        else:

            group_classification = "Requires Manual Review"

        group_results.append({

            "shipment_no": shipment_no,

            "records_count": len(group),

            "pair_comparisons": len(
                group_pair_results
            ),

            "exact_duplicate_pairs": sum(
                item == "Exact Duplicate"
                for item in classifications
            ),

            "normalized_match_pairs": sum(
                item == (
                    "Likely Duplicate - "
                    "Arabic Normalization Match"
                )
                for item in classifications
            ),

            "typographical_variation_pairs": sum(
                item == (
                    "Likely Duplicate - "
                    "Typographical Variation"
                )
                for item in classifications
            ),

            "potential_conflict_pairs": sum(
                item == "Potential Conflict"
                for item in classifications
            ),

            "group_classification": group_classification,

            "shipment_ids": ", ".join(
                str(record["id"])
                for record in records
            )
        })

    # ==================================
    # Convert results to DataFrames
    # ==================================

    pairs_df = pd.DataFrame(pair_results)

    groups_df = pd.DataFrame(group_results)

    # ==================================
    # Summary statistics
    # ==================================

    if pairs_df.empty:

        exact_count = 0
        normalized_count = 0
        typo_count = 0
        conflict_count = 0

    else:

        classifications = pairs_df["classification"]

        exact_count = (
            classifications == "Exact Duplicate"
        ).sum()

        normalized_count = (
            classifications
            == (
                "Likely Duplicate - "
                "Arabic Normalization Match"
            )
        ).sum()

        typo_count = (
            classifications
            == (
                "Likely Duplicate - "
                "Typographical Variation"
            )
        ).sum()

        conflict_count = (
            classifications == "Potential Conflict"
        ).sum()

    summary_df = pd.DataFrame([

        {
            "Metric": "Total shipments",
            "Count": len(df)
        },

        {
            "Metric": "Unique duplicated shipment numbers",
            "Count": len(groups_df)
        },

        {
            "Metric": "Records involved in duplicate numbers",
            "Count": len(duplicate_records)
        },

        {
            "Metric": "Total pair comparisons",
            "Count": len(pairs_df)
        },

        {
            "Metric": "Exact duplicate pairs",
            "Count": exact_count
        },

        {
            "Metric": "Arabic normalization matches",
            "Count": normalized_count
        },

        {
            "Metric": "Typographical variation pairs",
            "Count": typo_count
        },

        {
            "Metric": "Potential conflict pairs",
            "Count": conflict_count
        }

    ])

    # ==================================
    # Export Excel report
    # ==================================

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        groups_df.to_excel(
            writer,
            sheet_name="Duplicate Groups",
            index=False
        )

        pairs_df.to_excel(
            writer,
            sheet_name="Pair Comparison",
            index=False
        )

        duplicate_records.to_excel(
            writer,
            sheet_name="Duplicate Records",
            index=False
        )

    # ==================================
    # Display results
    # ==================================

    print("\nAnalysis completed!")

    print("\nSummary:")

    print(
        summary_df.to_string(index=False)
    )

    print("\nClassification results:")

    if not pairs_df.empty:

        classification_summary = (
            pairs_df.groupby("classification")
            .size()
            .reset_index(name="pairs_count")
        )

        print(
            classification_summary.to_string(
                index=False
            )
        )

        print("\nDetailed pair comparison:")

        print(
            pairs_df[
                [
                    "shipment_no",
                    "shipment_id_1",
                    "shipment_id_2",
                    "description_similarity",
                    "classification",
                    "different_columns"
                ]
            ].to_string(index=False)
        )

    print("\nExcel report saved to:")
    print(OUTPUT_FILE)

    return summary_df, groups_df, pairs_df


# ======================================
# Run
# ======================================

if __name__ == "__main__":

    analyze_shipment_duplicates()


