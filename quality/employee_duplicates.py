
import pandas as pd
import re
from itertools import combinations
from rapidfuzz import fuzz

from database import load_table


# ==========================================
# Configuration
# ==========================================

OUTPUT_FILE = "employee_duplicates_report.xlsx"

SIMILARITY_THRESHOLD = 70

FIELD_WEIGHTS = {
    "name_ar": 30,
    "phone": 25,
    "email": 25,
    "job_title": 10,
    "department": 10
}


# ==========================================
# Normalization
# ==========================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    # Remove Arabic diacritics and tatweel
    value = re.sub(r"[\u064B-\u065F\u0670ـ]", "", value)

    # Normalize Arabic letters
    value = re.sub(r"[أإآ]", "ا", value)
    value = value.replace("ى", "ي")
    value = value.replace("ة", "ه")

    # Normalize punctuation and spaces
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_phone(value):

    if pd.isna(value):
        return ""

    return re.sub(r"\D", "", str(value))


def normalize_email(value):

    if pd.isna(value):
        return ""

    return str(value).strip().lower()


# ==========================================
# Compare two values
# ==========================================

def compare_values(field, value1, value2):

    if field == "phone":
        value1 = normalize_phone(value1)
        value2 = normalize_phone(value2)

    elif field == "email":
        value1 = normalize_email(value1)
        value2 = normalize_email(value2)

    else:
        value1 = normalize_text(value1)
        value2 = normalize_text(value2)

    if not value1 or not value2:
        return None

    if field in ["name_ar", "job_title", "department"]:
        return fuzz.ratio(value1, value2)

    return 100.0 if value1 == value2 else 0.0


# ==========================================
# Compare two employees
# ==========================================

def compare_employees(employee1, employee2):

    phone_match = (
        compare_values(
            "phone",
            employee1["phone"],
            employee2["phone"]
        ) == 100
    )

    email_match = (
        compare_values(
            "email",
            employee1["email"],
            employee2["email"]
        ) == 100
    )

    # Require at least one matching contact field.
    # Name similarity alone is not enough.
    if not phone_match and not email_match:
        return None

    name_score = compare_values(
        "name_ar",
        employee1["name_ar"],
        employee2["name_ar"]
    )

    # Detect conflicting contact information
    phone1 = normalize_phone(employee1["phone"])
    phone2 = normalize_phone(employee2["phone"])

    email1 = normalize_email(employee1["email"])
    email2 = normalize_email(employee2["email"])

    phone_conflict = bool(
        phone1 and phone2 and phone1 != phone2
    )

    email_conflict = bool(
        email1 and email2 and email1 != email2
    )

    total_weight = 0
    weighted_score = 0

    matched_fields = []

    for field, weight in FIELD_WEIGHTS.items():

        similarity = compare_values(
            field,
            employee1[field],
            employee2[field]
        )

        if similarity is None:
            continue

        total_weight += weight
        weighted_score += similarity * weight

        if similarity == 100:
            matched_fields.append(field)

    if total_weight == 0:
        return None

    confidence = weighted_score / total_weight

    job_score = compare_values(
        "job_title",
        employee1["job_title"],
        employee2["job_title"]
    )

    department_score = compare_values(
        "department",
        employee1["department"],
        employee2["department"]
    )

    supporting_fields_match = (
        (job_score is not None and job_score >= 90)
        or
        (department_score is not None and department_score >= 90)
    )

    # Classification
    if confidence < SIMILARITY_THRESHOLD:
        return None

    if phone_match and email_match and name_score >= 70:
        status = "High-confidence candidate"

    elif (
        (phone_conflict or email_conflict)
        and not (phone_match and email_match)
    ):
        status = "Conflicting contact - Manual review"

    elif (
        (phone_match or email_match)
        and name_score >= 85
        and supporting_fields_match
    ):
        status = "Probable candidate"

    else:
        status = "Needs manual review"

    return {
        "similarity_percentage": round(confidence, 2),
        "name_similarity": round(name_score, 2),
        "phone_match": phone_match,
        "email_match": email_match,
        "matched_fields": ", ".join(matched_fields),
        "phone_conflict": phone_conflict,
        "email_conflict": email_conflict,
        "review_status": status
    }


# ==========================================
# Detect employee duplicates
# ==========================================

def detect_employee_duplicates():

    df = load_table("employees")

    required_columns = [
        "id",
        "name_ar",
        "job_title",
        "department",
        "phone",
        "email"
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

    # Compare each pair only once
    for index1, index2 in combinations(df.index, 2):

        employee1 = df.loc[index1]
        employee2 = df.loc[index2]

        comparison = compare_employees(
            employee1,
            employee2
        )

        if comparison is None:
            continue

        results.append({

            "record_1_id": employee1["id"],
            "record_2_id": employee2["id"],

            "name_1": employee1["name_ar"],
            "name_2": employee2["name_ar"],

            "job_title_1": employee1["job_title"],
            "job_title_2": employee2["job_title"],

            "department_1": employee1["department"],
            "department_2": employee2["department"],

            "phone_1": employee1["phone"],
            "phone_2": employee2["phone"],

            "email_1": employee1["email"],
            "email_2": employee2["email"],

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

    print("\n========== EMPLOYEE DUPLICATE AUDIT ==========\n")

    report = detect_employee_duplicates()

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

        print("\nCandidate pairs:\n")

        print(report.to_string(index=False))

        report.to_excel(
            OUTPUT_FILE,
            index=False
        )

        print(
            f"\nReport exported to: {OUTPUT_FILE}"
        )

    print("\nOriginal database was not modified.")
