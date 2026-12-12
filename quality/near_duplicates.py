
import pandas as pd
import re
from itertools import combinations
from rapidfuzz import fuzz

from database import load_table


# ==========================================
# Configuration
# ==========================================

SIMILARITY_THRESHOLD = 70
OUTPUT_FILE = "near_duplicates_customers_report.xlsx"

FIELD_WEIGHTS = {
    "name_ar": 20,
    "tax_id": 25,
    "commercial_reg": 20,
    "phone": 15,
    "email": 15,
    "city": 3,
    "governorate": 2
}

IDENTIFIER_FIELDS = [
    "tax_id",
    "commercial_reg",
    "phone",
    "email"
]


# ==========================================
# Normalization
# ==========================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = re.sub(r"[\u064B-\u065F\u0670ـ]", "", value)
    value = re.sub(r"[أإآ]", "ا", value)
    value = value.replace("ى", "ي")
    value = value.replace("ة", "ه")

    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_identifier(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    if value in ["", "nan", "none", "null"]:
        return ""

    return value


def normalize_phone(value):

    if pd.isna(value):
        return ""

    return re.sub(r"\D", "", str(value))


# ==========================================
# Compare fields
# ==========================================

def compare_values(field, value1, value2):

    if field == "name_ar":

        text1 = normalize_text(value1)
        text2 = normalize_text(value2)

        if not text1 or not text2:
            return None

        return fuzz.ratio(text1, text2)

    if field == "phone":

        value1 = normalize_phone(value1)
        value2 = normalize_phone(value2)

    elif field in ["tax_id", "commercial_reg"]:

        value1 = normalize_identifier(value1)
        value2 = normalize_identifier(value2)

    else:

        value1 = normalize_text(value1)
        value2 = normalize_text(value2)

    if not value1 or not value2:
        return None

    return 100.0 if value1 == value2 else 0.0


# ==========================================
# Multi-field comparison
# ==========================================

def compare_customers(customer1, customer2):

    total_weight = 0
    weighted_score = 0

    matched_fields = []
    matched_identifiers = []
    conflicting_identifiers = []

    name_similarity = 0

    for field, weight in FIELD_WEIGHTS.items():

        similarity = compare_values(
            field,
            customer1[field],
            customer2[field]
        )

        if similarity is None:
            continue

        total_weight += weight
        weighted_score += similarity * weight

        if similarity == 100:
            matched_fields.append(field)

            if field in IDENTIFIER_FIELDS:
                matched_identifiers.append(field)

        elif field in IDENTIFIER_FIELDS:
            value1 = normalize_identifier(customer1[field])
            value2 = normalize_identifier(customer2[field])

            if value1 and value2:
                conflicting_identifiers.append(field)

        if field == "name_ar":
            name_similarity = similarity

    if total_weight == 0:
        return None

    confidence = weighted_score / total_weight

    identifier_count = len(matched_identifiers)

    # Detect conflicting tax and commercial identifiers
    has_major_conflict = (
        "tax_id" in conflicting_identifiers
        and "commercial_reg" in conflicting_identifiers
    )

    if confidence < SIMILARITY_THRESHOLD:
        return None

    # A strong conflict must not be classified as high confidence
    if has_major_conflict:
        status = "Conflicting identifiers - Manual review"

    elif (
        identifier_count >= 2
        and name_similarity >= 70
    ):
        status = "High-confidence candidate"

    elif (
        identifier_count >= 1
        and name_similarity >= 80
    ):
        status = "Probable candidate"

    elif (
        identifier_count >= 1
        and name_similarity >= 65
    ):
        status = "Needs manual review"

    else:
        return None

    return {
        "similarity_percentage": round(confidence, 2),
        "name_similarity": round(name_similarity, 2),
        "matched_fields": ", ".join(matched_fields),
        "matched_identifiers": ", ".join(matched_identifiers),
        "matched_identifier_count": identifier_count,
        "conflicting_identifiers": ", ".join(
            conflicting_identifiers
        ),
        "review_status": status
    }


# ==========================================
# Customer duplicate detection
# ==========================================

def detect_customer_duplicates(threshold=SIMILARITY_THRESHOLD):

    df = load_table("customers")

    required_columns = [
        "id",
        "name_ar",
        "tax_id",
        "commercial_reg",
        "phone",
        "email",
        "city",
        "governorate"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    results = []

    for index1, index2 in combinations(df.index, 2):

        customer1 = df.loc[index1]
        customer2 = df.loc[index2]

        comparison = compare_customers(
            customer1,
            customer2
        )

        if comparison is None:
            continue

        if comparison["similarity_percentage"] < threshold:
            continue

        results.append({

            "record_1_id": customer1["id"],
            "record_2_id": customer2["id"],

            "name_1": customer1["name_ar"],
            "name_2": customer2["name_ar"],

            "tax_id_1": customer1["tax_id"],
            "tax_id_2": customer2["tax_id"],

            "commercial_reg_1": customer1["commercial_reg"],
            "commercial_reg_2": customer2["commercial_reg"],

            "phone_1": customer1["phone"],
            "phone_2": customer2["phone"],

            "email_1": customer1["email"],
            "email_2": customer2["email"],

            **comparison
        })

    report = pd.DataFrame(results)

    if not report.empty:

        report = report.sort_values(
            by="similarity_percentage",
            ascending=False
        ).reset_index(drop=True)

    return report


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":

    print("\n========== CUSTOMER MULTI-FIELD AUDIT ==========\n")

    report = detect_customer_duplicates()

    if report.empty:

        print("No candidate pairs found.")

    else:

        print("Total candidate pairs:", len(report))

        print("\nResults by review status:")

        print(
            report.groupby("review_status")
            .size()
            .to_string()
        )

        print("\nTop 30 candidate pairs:\n")

        print(
            report.head(30).to_string(index=False)
        )

        report.to_excel(
            OUTPUT_FILE,
            index=False
        )

        print(f"\nReport exported to: {OUTPUT_FILE}")

    print("\nOriginal database was not modified.")

