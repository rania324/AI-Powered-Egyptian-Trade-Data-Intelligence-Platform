
import sys
import re
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import load_table


# =========================================================
# CONFIGURATION
# =========================================================

SIMILARITY_THRESHOLD = 70
HIGH_SIMILARITY_THRESHOLD = 90

CONTAMINATION = 0.05
RANDOM_STATE = 42

OUTPUT_FILE = (
    PROJECT_ROOT / "shipment_ai_analysis.xlsx"
)


# =========================================================
# 1. TEXT PREPROCESSING
# =========================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    text = str(value).lower().strip()

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove punctuation while preserving letters and numbers
    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# =========================================================
# 2. LOAD AND PREPARE SHIPMENTS
# =========================================================

def load_shipments():

    print("\nLoading shipment data...")

    df = load_table("shipments").copy()

    required_columns = [
        "id",
        "shipment_no",
        "cargo_description",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["normalized_description"] = (
        df["cargo_description"].apply(normalize_text)
    )

    df = df[
        df["normalized_description"].str.len() > 0
    ].copy()

    print("Shipments with usable descriptions:", len(df))

    return df


# =========================================================
# 3. TF-IDF FEATURE EXTRACTION
# =========================================================

def extract_tfidf_features(df):

    print("\nExtracting TF-IDF character n-gram features...")

    descriptions = (
        df["normalized_description"].tolist()
    )

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
        max_features=5000,
        sublinear_tf=True,
    )

    features = vectorizer.fit_transform(
        descriptions
    )

    print("TF-IDF matrix shape:", features.shape)

    return vectorizer, features


# =========================================================
# 4. COSINE SIMILARITY ANALYSIS
# =========================================================

def analyze_similar_descriptions(df, features):

    print("\nAnalyzing similar shipment descriptions...")

    results = []

    # Only compare descriptions associated with the same
    # shipment number, as in the original analysis.
    duplicate_mask = (
        df["shipment_no"].notna()
        & df["shipment_no"].duplicated(keep=False)
    )

    duplicate_indices = df.index[duplicate_mask]

    if len(duplicate_indices) == 0:

        return pd.DataFrame()

    # Map original dataframe index to TF-IDF row position
    row_positions = {
        index: position
        for position, index in enumerate(df.index)
    }

    duplicate_groups = df.loc[
        duplicate_indices
    ].groupby("shipment_no")

    for shipment_no, group in duplicate_groups:

        records = list(group.iterrows())

        for (idx1, row1), (idx2, row2) in combinations(
            records, 2
        ):

            desc1 = row1["normalized_description"]
            desc2 = row2["normalized_description"]

            if desc1 == desc2:
                continue

            pos1 = row_positions[idx1]
            pos2 = row_positions[idx2]

            cosine_score = float(
                features[pos1].multiply(
                    features[pos2]
                ).sum()
            )

            cosine_percentage = cosine_score * 100

            fuzzy_score = fuzz.ratio(
                desc1,
                desc2
            )

            if cosine_percentage >= HIGH_SIMILARITY_THRESHOLD:

                classification = "Very Similar"

            elif cosine_percentage >= SIMILARITY_THRESHOLD:

                classification = "Moderately Similar"

            else:

                classification = "Different - Review"

            results.append({

                "shipment_no": shipment_no,

                "shipment_id_1": row1["id"],
                "shipment_id_2": row2["id"],

                "description_1": row1["cargo_description"],
                "description_2": row2["cargo_description"],

                "cosine_similarity_percentage": round(
                    cosine_percentage, 2
                ),

                "rapidfuzz_similarity_percentage": round(
                    fuzzy_score, 2
                ),

                "classification": classification,

            })

    return pd.DataFrame(results)


# =========================================================
# 5. BUILD NUMERICAL TEXT FEATURES
# =========================================================

def build_text_statistics(df):

    print("\nBuilding text statistics...")

    descriptions = df["normalized_description"]

    stats = pd.DataFrame(index=df.index)

    stats["character_count"] = (
        descriptions.str.len()
    )

    stats["word_count"] = (
        descriptions.str.split().str.len()
    )

    stats["unique_word_count"] = (
        descriptions.apply(
            lambda x: len(set(x.split()))
        )
    )

    stats["average_word_length"] = (
        descriptions.apply(
            lambda x: (
                np.mean([len(w) for w in x.split()])
                if x.split()
                else 0
            )
        )
    )

    stats["digit_count"] = (
        descriptions.str.count(r"\d")
    )

    stats["uppercase_ratio"] = (
        df["cargo_description"]
        .fillna("")
        .astype(str)
        .apply(
            lambda x: (
                sum(c.isupper() for c in x) / len(x)
                if len(x) else 0
            )
        )
    )

    stats = stats.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    return stats


# =========================================================
# 6. ISOLATION FOREST ANOMALY DETECTION
# =========================================================

def detect_description_anomalies(df, stats):

    print("\nRunning Isolation Forest...")

    if len(df) < 10:

        print(
            "Not enough records for reliable "
            "Isolation Forest analysis."
        )

        result = df[
            ["id", "shipment_no", "cargo_description"]
        ].copy()

        result["anomaly_label"] = "Not Evaluated"
        result["anomaly_score"] = np.nan
        result["anomaly_status"] = "Insufficient Data"

        return result

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        stats
    )

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
    )

    predictions = model.fit_predict(
        scaled_features
    )

    decision_scores = model.decision_function(
        scaled_features
    )

    result = df[
        ["id", "shipment_no", "cargo_description"]
    ].copy()

    result["anomaly_label"] = predictions

    # Lower decision function values indicate more unusual records.
    result["anomaly_score"] = np.round(
        -decision_scores,
        6
    )

    result["anomaly_status"] = np.where(
        predictions == -1,
        "Suspicious - AI Review",
        "Normal Pattern"
    )

    result = result.sort_values(
        "anomaly_score",
        ascending=False
    )

    return result


# =========================================================
# 7. CREATE AI SUMMARY
# =========================================================

def create_ai_summary(
    df,
    similarity_results,
    anomaly_results
):

    summary = []

    total = len(df)

    anomaly_count = int(
        (
            anomaly_results["anomaly_label"] == -1
        ).sum()
    ) if "anomaly_label" in anomaly_results.columns else 0

    summary.append({
        "metric": "Shipments with usable descriptions",
        "value": total,
    })

    summary.append({
        "metric": "Similar description pairs",
        "value": len(similarity_results),
    })

    summary.append({
        "metric": "AI detected anomalies",
        "value": anomaly_count,
    })

    summary.append({
        "metric": "Anomaly percentage",
        "value": round(
            anomaly_count / total * 100,
            2
        ) if total else 0,
    })

    summary.append({
        "metric": "Cosine similarity threshold",
        "value": SIMILARITY_THRESHOLD,
    })

    summary.append({
        "metric": "Isolation Forest contamination",
        "value": CONTAMINATION,
    })

    return pd.DataFrame(summary)


# =========================================================
# 8. EXPORT RESULTS
# =========================================================

def export_results(
    similarity_results,
    anomaly_results,
    text_statistics,
    summary
):

    print("\nExporting AI reports...")

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        similarity_results.to_excel(
            writer,
            sheet_name="Similar Descriptions",
            index=False
        )

        anomaly_results.to_excel(
            writer,
            sheet_name="AI Anomalies",
            index=False
        )

        text_statistics.to_excel(
            writer,
            sheet_name="Text Features",
            index=True
        )

        summary.to_excel(
            writer,
            sheet_name="AI Summary",
            index=False
        )

    print("\nAI report saved to:")
    print(OUTPUT_FILE)


# =========================================================
# 9. MAIN
# =========================================================

def main():

    print("=" * 70)
    print("EGYPT TRADE - AI SHIPMENT DESCRIPTION ANALYSIS")
    print("=" * 70)

    df = load_shipments()

    if df.empty:

        print(
            "No usable shipment descriptions found."
        )

        return

    # TF-IDF
    vectorizer, tfidf_features = (
        extract_tfidf_features(df)
    )

    # Similarity analysis
    similarity_results = (
        analyze_similar_descriptions(
            df,
            tfidf_features
        )
    )

    # Numerical features
    text_statistics = build_text_statistics(
        df
    )

    # Anomaly detection
    anomaly_results = (
        detect_description_anomalies(
            df,
            text_statistics
        )
    )

    # Summary
    summary = create_ai_summary(
        df,
        similarity_results,
        anomaly_results
    )

    # Export
    export_results(
        similarity_results,
        anomaly_results,
        text_statistics,
        summary
    )

    # Console output
    print("\n" + "=" * 70)
    print("AI ANALYSIS RESULTS")
    print("=" * 70)

    print("\nAI Summary:")
    print(summary.to_string(index=False))

    print("\nTop 10 suspicious descriptions:")

    suspicious = anomaly_results[
        anomaly_results["anomaly_label"] == -1
    ]

    if not suspicious.empty:

        print(
            suspicious.head(10).to_string(index=False)
        )

    else:

        print("No anomalies detected.")

    print("\nSimilar description pairs:")

    print(len(similarity_results))

    print("\nAnalysis completed successfully.")

    print(
        "Original MySQL database was NOT modified."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

