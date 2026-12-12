
import sys
import re
from pathlib import Path
from itertools import combinations

import pandas as pd
from rapidfuzz import fuzz


# ==========================================
# 1. Project path and database import
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


# ==========================================
# 2. Configuration
# ==========================================

OUTPUT_FILE = PROJECT_ROOT / "supplier_duplicates_report.xlsx"

NAME_THRESHOLD = 85

IDENTIFIER_WEIGHTS = {
    "vat_no": 30,
    "email": 25,
    "phone": 25
}

NAME_WEIGHT = 15
COUNTRY_WEIGHT = 3
CITY_WEIGHT = 2


# ==========================================
# 3. Normalization functions
# ==========================================

def normalize_vat(value):
    """
    Normalize VAT numbers.
    Keep letters and digits, remove spaces and punctuation.
    """

    if pd.isna(value):
        return ""

    value = str(value).strip().upper()

    return re.sub(r"[^A-Z0-9]", "", value)


def normalize_email(value):
    """
    Normalize email addresses.
    """

    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def normalize_phone(value):
    """
    Normalize phone numbers.
    Keep digits only.
    """

    if pd.isna(value):
        return ""

    return re.sub(r"\D", "", str(value))


def normalize_name(value):
    """
    Normalize English supplier names.
    Remove punctuation and common legal suffixes.
    """

    if pd.isna(value):
        return ""

    value = str(value).lower().strip()

    value = re.sub(r"[^a-z0-9\s]", " ", value)

    words = value.split()

    suffixes = [
        "private limited",
        "pvt ltd",
        "pvt",
        "limited",
        "ltd",
        "llc",
        "incorporated",
        "inc",
        "corporation",
        "corp",
        "gmbh",
        "sarl",
        "spa",
        "s p a",
        "ltda",
        "s l",
        "fze",
        "a s"
    ]

    # Remove suffixes only from the end of the name
    changed = True

    while changed and words:

        changed = False

        for suffix in sorted(
            suffixes,
            key=lambda item: len(item.split()),
            reverse=True
        ):

            suffix_words = suffix.split()

            if words[-len(suffix_words):] == suffix_words:

                words = words[:-len(suffix_words)]

                changed = True

                break

    return " ".join(words)


def normalize_location(value):

    if pd.isna(value):
        return ""

    return str(value).strip().lower()


# ==========================================
# 4. Compare identifiers
# ==========================================

def compare_identifiers(row1, row2):

    value1 = {
        "vat_no": normalize_vat(row1["vat_no"]),
        "email": normalize_email(row1["email"]),
        "phone": normalize_phone(row1["phone"])
    }

    value2 = {
        "vat_no": normalize_vat(row2["vat_no"]),
        "email": normalize_email(row2["email"]),
        "phone": normalize_phone(row2["phone"])
    }

    matches = {}
    conflicts = []

    for field in IDENTIFIER_WEIGHTS:

        first = value1[field]
        second = value2[field]

        matches[field] = bool(
            first and second and first == second
        )

        if first and second and first != second:
            conflicts.append(field)

    matched_identifiers = [
        field
        for field, matched in matches.items()
        if matched
    ]

    return {
        "matches": matches,
        "matched_identifiers": matched_identifiers,
        "conflicting_identifiers": conflicts,
        "matched_identifier_count": len(matched_identifiers)
    }


# ==========================================
# 5. Compare two suppliers
# ==========================================

def compare_suppliers(row1, row2):

    identifier_result = compare_identifiers(
        row1,
        row2
    )

    matches = identifier_result["matches"]

    matched_identifiers = (
        identifier_result["matched_identifiers"]
    )

    conflicting_identifiers = (
        identifier_result["conflicting_identifiers"]
    )

    identifier_count = (
        identifier_result["matched_identifier_count"]
    )

    # Compare company names
    name1 = normalize_name(row1["name_en"])
    name2 = normalize_name(row2["name_en"])

    if name1 and name2:

        name_similarity = fuzz.token_sort_ratio(
            name1,
            name2
        )

    else:

        name_similarity = 0

    # Compare country
    country1 = normalize_location(row1["country"])
    country2 = normalize_location(row2["country"])

    country_match = bool(
        country1 and country2 and country1 == country2
    )

    # Compare city
    city1 = normalize_location(row1["city"])
    city2 = normalize_location(row2["city"])

    city_match = bool(
        city1 and city2 and city1 == city2
    )

    # ======================================
    # Calculate matching score
    # ======================================

    score = sum(
        IDENTIFIER_WEIGHTS[field]
        for field, matched in matches.items()
        if matched
    )

    score += NAME_WEIGHT * name_similarity / 100

    if country_match:
        score += COUNTRY_WEIGHT

    if city_match:
        score += CITY_WEIGHT

    score = round(score, 2)

    # ======================================
    # Classification
    # ======================================

    if (
        identifier_count >= 2
        and name_similarity >= 80
        and country_match
    ):

        classification = "High-confidence candidate"

    elif (
        identifier_count >= 1
        and name_similarity >= NAME_THRESHOLD
        and country_match
        and city_match
    ):

        classification = "Probable candidate"

    else:

        classification = "Manual review"

    # ======================================
    # Explain detection reasons
    # ======================================

    reasons = []

    for field, matched in matches.items():

        if matched:

            reasons.append(
                f"Exact {field} match"
            )

    if name_similarity >= NAME_THRESHOLD:

        reasons.append(
            f"Similar company name ({name_similarity:.2f}%)"
        )

    if country_match:
        reasons.append("Same country")

    if city_match:
        reasons.append("Same city")

    if conflicting_identifiers:

        reasons.append(
            "Conflicting identifiers: "
            + ", ".join(conflicting_identifiers)
        )

    if not reasons:

        reasons.append(
            "Requires manual investigation"
        )

    return {

        "matched_vat": matches["vat_no"],

        "matched_email": matches["email"],

        "matched_phone": matches["phone"],

        "matched_identifier_count": identifier_count,

        "matched_identifiers": ", ".join(
            matched_identifiers
        ),

        "conflicting_identifiers": ", ".join(
            conflicting_identifiers
        ),

        "name_similarity": round(
            name_similarity, 2
        ),

        "country_match": country_match,

        "city_match": city_match,

        "confidence_score": score,

        "classification": classification,

        "reasons": "; ".join(reasons)
    }


# ==========================================
# 6. Detect supplier duplicate candidates
# ==========================================

def detect_supplier_duplicates():

    print("\nLoading suppliers from MySQL...")

    df = load_table("suppliers")

    required_columns = [
        "id",
        "name_en",
        "country",
        "city",
        "email",
        "phone",
        "vat_no"
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Total suppliers:", len(df))

    results = []

    total_pairs = len(df) * (len(df) - 1) // 2

    print("Total possible pairs:", total_pairs)

    checked_pairs = 0

    for index1, index2 in combinations(df.index, 2):

        row1 = df.loc[index1]
        row2 = df.loc[index2]

        checked_pairs += 1

        comparison = compare_suppliers(
            row1,
            row2
        )

        # ==================================
        # Candidate generation
        # ==================================
        # At least one exact identifier must match.
        # Name similarity alone is NOT enough.

        has_identifier_match = (
            comparison["matched_identifier_count"] >= 1
        )

        if not has_identifier_match:
            continue

        result = {

            "supplier_id_1": row1["id"],

            "supplier_name_1": row1["name_en"],

            "country_1": row1["country"],

            "city_1": row1["city"],

            "supplier_id_2": row2["id"],

            "supplier_name_2": row2["name_en"],

            "country_2": row2["country"],

            "city_2": row2["city"],

            **comparison
        }

        results.append(result)

    results_df = pd.DataFrame(results)

    if not results_df.empty:

        results_df = results_df.sort_values(
            by="confidence_score",
            ascending=False
        ).reset_index(drop=True)

    print("\nComparison completed.")

    print("Pairs checked:", checked_pairs)

    print("Candidate pairs found:", len(results_df))

    return results_df


# ==========================================
# 7. Generate summary
# ==========================================

def generate_summary(results_df):

    if results_df.empty:

        return pd.DataFrame({

            "Metric": [
                "Total candidate pairs",
                "High-confidence candidates",
                "Probable candidates",
                "Manual review candidates"
            ],

            "Count": [0, 0, 0, 0]

        })

    counts = results_df["classification"].value_counts()

    return pd.DataFrame({

        "Metric": [

            "Total candidate pairs",

            "High-confidence candidates",

            "Probable candidates",

            "Manual review candidates"

        ],

        "Count": [

            len(results_df),

            counts.get(
                "High-confidence candidate", 0
            ),

            counts.get(
                "Probable candidate", 0
            ),

            counts.get(
                "Manual review", 0
            )

        ]

    })


# ==========================================
# 8. Export Excel report
# ==========================================

def export_supplier_report(results_df):

    summary_df = generate_summary(results_df)

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        summary_df.to_excel(

            writer,

            sheet_name="Summary",

            index=False

        )

        results_df.to_excel(

            writer,

            sheet_name="Supplier Candidates",

            index=False

        )

        if not results_df.empty:

            high_confidence = results_df[
                results_df["classification"]
                == "High-confidence candidate"
            ]

            high_confidence.to_excel(

                writer,

                sheet_name="High Confidence",

                index=False

            )

            probable = results_df[
                results_df["classification"]
                == "Probable candidate"
            ]

            probable.to_excel(

                writer,

                sheet_name="Probable Candidates",

                index=False

            )

    print("\nExcel report exported successfully!")

    print("File:", OUTPUT_FILE)

    print("\nSummary:")

    print(summary_df.to_string(index=False))


# ==========================================
# 9. Main execution
# ==========================================

if __name__ == "__main__":

    try:

        results = detect_supplier_duplicates()

        export_supplier_report(results)

        if not results.empty:

            print("\nDetected supplier pairs:\n")

            display_columns = [

                "supplier_id_1",

                "supplier_name_1",

                "supplier_id_2",

                "supplier_name_2",

                "matched_identifiers",

                "name_similarity",

                "confidence_score",

                "classification",

                "reasons"

            ]

            print(

                results[display_columns]
                .to_string(index=False)

            )

        else:

            print("\nNo supplier duplicate candidates found.")

    except Exception as error:

        print("\nAn error occurred:")

        print(type(error).__name__, ":", error)

