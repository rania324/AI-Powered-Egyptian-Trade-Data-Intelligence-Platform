
import sys
from pathlib import Path

# Add the main project folder to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from rapidfuzz import fuzz
from database import load_table


df = load_table("ports")


def normalize(value):
    if pd.isna(value):
        return ""

    value = str(value).lower().strip()

    for word in ["ميناء", "مطار", "port", "airport"]:
        value = value.replace(word, "")

    return " ".join(value.split())


results = []

for i in range(len(df)):
    for j in range(i + 1, len(df)):

        row1 = df.iloc[i]
        row2 = df.iloc[j]

        ar_score = fuzz.ratio(
            normalize(row1["name_ar"]),
            normalize(row2["name_ar"])
        )

        en_score = fuzz.ratio(
            normalize(row1["name_en"]),
            normalize(row2["name_en"])
        )

        if max(ar_score, en_score) >= 85:
            results.append({
                "id_1": row1["id"],
                "name_ar_1": row1["name_ar"],
                "name_en_1": row1["name_en"],
                "id_2": row2["id"],
                "name_ar_2": row2["name_ar"],
                "name_en_2": row2["name_en"],
                "arabic_similarity": ar_score,
                "english_similarity": en_score,
                "same_type": row1["port_type"] == row2["port_type"],
                "same_city": row1["city"] == row2["city"]
            })


result_df = pd.DataFrame(results)

if not result_df.empty:
    output_path = PROJECT_ROOT / "ports_duplicates_report.xlsx"
    result_df.to_excel(output_path, index=False)
    print(f"Report saved to: {output_path}")

print("Total ports:", len(df))
print("Candidate pairs:", len(result_df))

if not result_df.empty:
    print(result_df.to_string(index=False))
else:
    print("No similar port names detected.")
