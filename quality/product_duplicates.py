
import sys
from pathlib import Path
from itertools import combinations
import re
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

OUTPUT_FILE = PROJECT_ROOT / "product_duplicates_report.xlsx"

ARABIC_WEIGHT = 35
ENGLISH_WEIGHT = 35
HS_WEIGHT = 20
CATEGORY_WEIGHT = 5
UNIT_WEIGHT = 5

HIGH_ARABIC_THRESHOLD = 95
HIGH_ENGLISH_THRESHOLD = 90
PROBABLE_ARABIC_THRESHOLD = 95
PROBABLE_ENGLISH_THRESHOLD = 75


# ======================================
# Normalization
# ======================================

def normalize_arabic(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    # Remove Arabic diacritics and tatweel
    value = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", value)

    # Normalize Arabic letters
    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }

    for old, new in replacements.items():
        value = value.replace(old, new)

    # Remove punctuation and extra spaces
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip().lower()


def normalize_english(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_code(value):
    if pd.isna(value):
        return ""

    return re.sub(r"\D", "", str(value))


def normalize_general(value):
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


# ======================================
# Similarity
# ======================================

def calculate_similarity(value1, value2, normalizer):
    value1 = normalizer(value1)
    value2 = normalizer(value2)

    if not value1 or not value2:
        return 0

    return fuzz.token_sort_ratio(value1, value2)


# ======================================
# Compare two products
# ======================================

def compare_products(product1, product2):

    arabic_similarity = calculate_similarity(
        product1["name_ar"],
        product2["name_ar"],
        normalize_arabic
    )

    english_similarity = calculate_similarity(
        product1["name_en"],
        product2["name_en"],
        normalize_english
    )

    hs1 = normalize_code(product1["hs_code"])
    hs2 = normalize_code(product2["hs_code"])

    category1 = normalize_general(product1["category"])
    category2 = normalize_general(product2["category"])

    unit1 = normalize_general(product1["unit"])
    unit2 = normalize_general(product2["unit"])

    hs_match = bool(hs1 and hs2 and hs1 == hs2)
    category_match = bool(category1 and category2 and category1 == category2)
    unit_match = bool(unit1 and unit2 and unit1 == unit2)

    score = (
        arabic_similarity * ARABIC_WEIGHT / 100
        + english_similarity * ENGLISH_WEIGHT / 100
        + (HS_WEIGHT if hs_match else 0)
        + (CATEGORY_WEIGHT if category_match else 0)
        + (UNIT_WEIGHT if unit_match else 0)
    )

    # ==================================
    # Classification
    # ==================================

    if (
        hs_match
        and category_match
        and unit_match
        and arabic_similarity >= HIGH_ARABIC_THRESHOLD
        and english_similarity >= HIGH_ENGLISH_THRESHOLD
    ):

        classification = "High-confidence candidate"

    elif (
        hs_match
        and category_match
        and unit_match
        and arabic_similarity >= PROBABLE_ARABIC_THRESHOLD
        and english_similarity >= PROBABLE_ENGLISH_THRESHOLD
    ):

        classification = "Probable candidate"

    else:

        classification = "Manual review"

    return {
        "product_id_1": product1["id"],
        "product_id_2": product2["id"],
        "name_ar_1": product1["name_ar"],
        "name_ar_2": product2["name_ar"],
        "name_en_1": product1["name_en"],
        "name_en_2": product2["name_en"],
        "hs_code_1": product1["hs_code"],
        "hs_code_2": product2["hs_code"],
        "category_1": product1["category"],
        "category_2": product2["category"],
        "unit_1": product1["unit"],
        "unit_2": product2["unit"],
        "arabic_similarity": round(arabic_similarity, 2),
        "english_similarity": round(english_similarity, 2),
        "hs_match": hs_match,
        "category_match": category_match,
        "unit_match": unit_match,
        "similarity_score": round(score, 2),
        "classification": classification
    }


# ======================================
# Main detection
# ======================================

def detect_product_duplicates():

    print("Loading products from MySQL...")

    df = load_table("products")

    print(f"Total products: {len(df)}")

    required_columns = [
        "id",
        "name_ar",
        "name_en",
        "category",
        "unit",
        "hs_code"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    results = []
    shared_hs_review = []

    total_pairs = len(df) * (len(df) - 1) // 2

    print(f"Total possible pairs: {total_pairs}")

    # Compare all product pairs
    for product1, product2 in combinations(
        df.to_dict("records"), 2
    ):

        hs1 = normalize_code(product1["hs_code"])
        hs2 = normalize_code(product2["hs_code"])

        # Candidate generation:
        # Only compare products sharing HS code
        if not hs1 or hs1 != hs2:
            continue

        comparison = compare_products(product1, product2)

        # Candidate conditions
        if (
            comparison["category_match"]
            and comparison["unit_match"]
            and (
                comparison["arabic_similarity"] >= 85
                or comparison["english_similarity"] >= 85
            )
        ):

            results.append(comparison)

        else:

            shared_hs_review.append({
                "product_id_1": product1["id"],
                "product_id_2": product2["id"],
                "name_ar_1": product1["name_ar"],
                "name_ar_2": product2["name_ar"],
                "name_en_1": product1["name_en"],
                "name_en_2": product2["name_en"],
                "hs_code": product1["hs_code"],
                "arabic_similarity": comparison["arabic_similarity"],
                "english_similarity": comparison["english_similarity"],
                "category_match": comparison["category_match"],
                "unit_match": comparison["unit_match"],
                "review_reason": "Shared HS code but failed candidate conditions"
            })

    results_df = pd.DataFrame(results)
    review_df = pd.DataFrame(shared_hs_review)

    # ==================================
    # Summary
    # ==================================

    if not results_df.empty:

        high_count = (
            results_df["classification"]
            == "High-confidence candidate"
        ).sum()

        probable_count = (
            results_df["classification"]
            == "Probable candidate"
        ).sum()

        manual_count = (
            results_df["classification"]
            == "Manual review"
        ).sum()

    else:

        high_count = 0
        probable_count = 0
        manual_count = 0

    summary_df = pd.DataFrame([
        {
            "Metric": "Total products",
            "Value": len(df)
        },
        {
            "Metric": "Total possible pairs",
            "Value": total_pairs
        },
        {
            "Metric": "Duplicate candidate pairs",
            "Value": len(results_df)
        },
        {
            "Metric": "High-confidence candidates",
            "Value": high_count
        },
        {
            "Metric": "Probable candidates",
            "Value": probable_count
        },
        {
            "Metric": "Manual review candidates",
            "Value": manual_count
        },
        {
            "Metric": "Shared HS pairs requiring review",
            "Value": len(review_df)
        }
    ])

    # ==================================
    # Export Excel report
    # ==================================

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        results_df.to_excel(
            writer,
            sheet_name="Duplicate Candidates",
            index=False
        )

        review_df.to_excel(
            writer,
            sheet_name="Shared HS Review",
            index=False
        )

    # ==================================
    # Display results
    # ==================================

    print("\nComparison completed!")

    print(f"Pairs checked: {total_pairs}")
    print(f"Duplicate candidates found: {len(results_df)}")
    print(f"Shared HS pairs requiring review: {len(review_df)}")

    print("\nSummary:")
    print(summary_df.to_string(index=False))

    print(f"\nExcel report saved to:\n{OUTPUT_FILE}")

    return results_df, review_df, summary_df


# ======================================
# Run
# ======================================

if __name__ == "__main__":

    detect_product_duplicates()

