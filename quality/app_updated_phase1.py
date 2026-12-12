import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from difflib import SequenceMatcher

try:
    from database import get_tables, load_table
    DATABASE_MODULE_AVAILABLE = True
except Exception as database_import_error:
    DATABASE_MODULE_AVAILABLE = False
    DATABASE_IMPORT_ERROR = database_import_error


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

QUALITY_FILE = PROJECT_ROOT / "overall_quality_report.xlsx"
TEXT_AI_FILE = PROJECT_ROOT / "shipment_ai_analysis.xlsx"
NUMERIC_AI_FILE = PROJECT_ROOT / "ai_numeric_anomaly_report.xlsx"
METRICS_FILE = PROJECT_ROOT / "quality_metrics_report.xlsx"

st.set_page_config(
    page_title="EgyptTradeAI | Data Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Design palette
NAVY = "#101827"
BLUE = "#3678B7"
TEAL = "#19A7A0"
GOLD = "#E5AD55"
RED = "#E46B70"
PURPLE = "#9584D8"
MUTED = "#A8B5C7"

CHART_COLORS = [
    BLUE, TEAL, GOLD, PURPLE, RED,
    "#6D9DC5", "#6CBFAF", "#D79A65"
]


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

    .stApp {
        background-color: #101827;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #172438 0%,
            #101827 100%
        );
        border-right: 1px solid #26364C;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #FFFFFF;
    }

    .main-title {
        color: #FFFFFF;
        font-size: 38px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 0;
    }

    .main-subtitle {
        color: #A8B5C7;
        font-size: 14px;
        margin-top: 5px;
        margin-bottom: 28px;
    }

    .section-heading {
        color: #FFFFFF;
        font-size: 23px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    .section-description {
        color: #A8B5C7;
        font-size: 13px;
        margin-top: -8px;
        margin-bottom: 18px;
    }

    .metric-card {
        background: linear-gradient(
            135deg,
            #1D2B40,
            #172438
        );
        border: 1px solid #2B405B;
        border-radius: 15px;
        padding: 19px;
        min-height: 112px;
    }

    .metric-label {
        color: #A8B5C7;
        font-size: 13px;
        font-weight: 500;
    }

    .metric-value {
        color: #FFFFFF;
        font-size: 30px;
        font-weight: 750;
        margin-top: 9px;
    }

    .metric-caption {
        color: #19A7A0;
        font-size: 12px;
        margin-top: 3px;
    }

    .info-panel {
        background-color: #19283C;
        border: 1px solid #2B405B;
        border-radius: 14px;
        padding: 18px;
        margin-top: 10px;
        margin-bottom: 10px;
    }

    .footer {
        color: #8090A5;
        text-align: center;
        font-size: 12px;
        padding: 20px;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(
            135deg,
            #1D2B40,
            #172438
        );
        border: 1px solid #2B405B;
        border-radius: 14px;
        padding: 17px;
    }

    div[data-testid="stMetricLabel"] {
        color: #A8B5C7;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #2B405B;
        border-radius: 12px;
        overflow: hidden;
    }

    .stButton > button,
    .stDownloadButton > button {
        background-color: #19A7A0;
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #148A85;
        color: white;
        border: none;
    }

    div[data-baseweb="select"] > div {
        border-radius: 9px;
    }

    hr {
        border-color: #2B405B;
    }

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. COMMON FUNCTIONS
# =========================================================

@st.cache_data
def load_excel_report(file_path_string):

    file_path = Path(file_path_string)

    if not file_path.exists():
        return {}

    excel = pd.ExcelFile(file_path)

    result = {}

    for sheet in excel.sheet_names:

        result[sheet] = pd.read_excel(
            file_path,
            sheet_name=sheet
        )

    return result


def get_sheet(report, name):

    return report.get(
        name,
        pd.DataFrame()
    )


def number(value):

    try:

        if pd.isna(value):
            return "N/A"

        return f"{int(value):,}"

    except (ValueError, TypeError):

        return "N/A"


def metric_card(label, value, caption=""):

    caption_html = (
        f'<div class="metric-caption">{caption}</div>'
        if caption else ""
    )

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {caption_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title, description=None):

    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if description:

        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True
        )


DISPLAY_NAMES = {
    "table": "Database Table",
    "total_records": "Total Records",
    "total_columns": "Total Columns",
    "missing_cells": "Missing Cells",
    "columns_with_missing_values": "Columns with Missing Values",
    "exact_duplicate_extra_records": "Exact Duplicate Rows",
    "high_issue_instances": "High-Severity Issue Instances",
    "review_issue_instances": "Review Issue Instances",
    "total_issue_instances": "Total Issue Instances",
    "unique_affected_records": "Unique Affected Records",
    "issue_instances": "Issue Instances",
    "issue_type": "Issue Type",
    "severity": "Severity",
    "severity_normalized": "Severity",
    "affected_records": "Affected Records",
    "candidate_pairs": "Candidate Pairs",
    "unique_records_in_pairs": "Unique Records in Pairs",
    "classification": "Classification",
    "column": "Column",
    "metric": "Metric",
    "value": "Value",
    "record_type": "Record Type",
    "analysis_group": "Currency / Analysis Group",
    "anomaly_records": "Detected Anomalies",
    "anomaly_percentage": "Anomaly Percentage (%)",
    "anomaly_label": "AI Prediction (-1 = Anomaly, 1 = Normal)",
    "anomaly_score": "Model Anomaly Score (not a probability)",
    "anomaly_status": "AI Review Status",
    "cosine_similarity_percentage": "Cosine Similarity (%)",
    "rapidfuzz_similarity_percentage": "Text Similarity (%)",
    "shipment_no": "Shipment Number",
    "shipment_id_1": "Shipment ID 1",
    "shipment_id_2": "Shipment ID 2",
    "description_1": "Description 1",
    "description_2": "Description 2",
    "cargo_description": "Cargo Description",
    "record_id": "Record ID",
    "employee_id": "Employee ID",
    "supplier_id": "Supplier ID",
    "product_id": "Product ID",
    "shipment_id": "Shipment ID",
    "invoice_id": "Invoice ID",
    "invoice_no": "Invoice Number",
    "declaration_no": "Declaration Number",
    "commercial_reg": "Commercial Registration",
    "tax_id": "Tax ID",
    "vat_no": "VAT Number",
    "phone": "Phone",
    "email": "Email",
    "name_ar": "Arabic Name",
    "name_en": "English Name",
    "high_affected_records": "High-Severity Affected Records",
    "data_quality_score": "Data Quality Score (/100)",
    "evaluated_records": "Evaluated Records",
    "unique_high_affected_records": "Unique High-Severity Affected Records",
    "evaluation_coverage_percentage": "Evaluation Coverage (%)",
    "source_report": "Source Report",
    "recommendation": "Recommended Action",
    "description": "Finding Description",
}

def show_table(df, height=400):

    if df is None or df.empty:
        st.info("No records available.")
        return

    display_df = df.copy()
    display_df = display_df.rename(
        columns={col: DISPLAY_NAMES.get(col, col.replace("_", " ").title())
                 for col in display_df.columns}
    )

    # "Unspecified" in this report means the finding is record-level or
    # involves more than one field; it is not a real database column.
    for display_col in ["Column"]:
        if display_col in display_df.columns:
            display_df[display_col] = display_df[display_col].replace(
                {"Unspecified": "Record-level / multiple fields",
                 "unspecified": "Record-level / multiple fields"}
            )

    # Some cross-record review categories have issue counts but no reliable
    # row-level affected-record count in the source summary. Avoid showing
    # a misleading zero in those cases.
    if "Affected Records" in display_df.columns and "Issue Instances" in display_df.columns:
        affected = pd.to_numeric(display_df["Affected Records"], errors="coerce")
        instances = pd.to_numeric(display_df["Issue Instances"], errors="coerce")
        mask = (affected == 0) & (instances > 0)
        display_df.loc[mask, "Affected Records"] = "Not quantified in source report"

    st.dataframe(
        display_df,
        width="stretch",
        height=height,
        hide_index=True
    )


def show_bar(
    df,
    x,
    y,
    title,
    color=None,
    orientation="v"
):

    if df.empty:
        st.info("No chart data available.")
        return

    if orientation == "h":

        fig = px.bar(
            df,
            x=x,
            y=y,
            color=color,
            orientation="h",
            color_discrete_sequence=CHART_COLORS,
            title=title,
            template="plotly_dark"
        )

    else:

        fig = px.bar(
            df,
            x=x,
            y=y,
            color=color,
            color_discrete_sequence=CHART_COLORS,
            title=title,
            template="plotly_dark"
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#DCE6F1",
        title_font_size=17,
        margin=dict(l=15, r=15, t=55, b=15),
        legend_title_font_color="#A8B5C7"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


def show_donut(df, names, values, title):

    if df.empty:
        st.info("No chart data available.")
        return

    fig = px.pie(
        df,
        names=names,
        values=values,
        hole=0.58,
        title=title,
        color_discrete_sequence=CHART_COLORS,
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#DCE6F1",
        title_font_size=17,
        margin=dict(l=15, r=15, t=55, b=15)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


def download_report(file_path, label):

    if file_path.exists():

        with open(file_path, "rb") as file:

            st.download_button(
                label=label,
                data=file.read(),
                file_name=file_path.name,
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                width="stretch"
            )

    else:

        st.warning(
            f"File not found: {file_path.name}"
        )


def safe_sum(df, column):

    if df.empty or column not in df.columns:
        return 0

    return pd.to_numeric(
        df[column],
        errors="coerce"
    ).fillna(0).sum()



# =========================================================
# LIVE DATABASE QUALITY CHECKS (READ ONLY)
# =========================================================

@st.cache_data(ttl=300, show_spinner=False)
def get_live_table_data(table_name):
    """Read a table from MySQL. The database helper uses SELECT only."""
    return load_table(table_name)


def _is_blank(series):
    return series.isna() | series.astype(str).str.strip().eq("")


def build_live_quality_findings(table_name, df, all_data):
    """Return row-level findings using explicit, reviewable validation rules."""
    findings = []
    finding_columns = [
        "table", "record_id", "column", "issue_type", "rule", "value",
        "related_record_id", "similarity_percentage", "related_value"
    ]
    if df.empty:
        return pd.DataFrame(columns=finding_columns)

    id_col = "id" if "id" in df.columns else None
    ids = df[id_col] if id_col else pd.Series(df.index, index=df.index)

    def add(mask, column, issue_type, rule):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        for idx in df.index[mask]:
            value = df.at[idx, column] if column in df.columns else None
            findings.append({
                "table": table_name,
                "record_id": ids.loc[idx],
                "column": column,
                "issue_type": issue_type,
                "rule": rule,
                "value": value
            })

    # Missing values: count only empty values in columns, not IDs.
    # supplier_id is conditionally required for shipments: imports need a
    # supplier, while exports do not. Unknown shipment types are not exempt.
    for col in df.columns:
        if col.lower() == "id":
            continue
        if table_name == "shipments" and col == "supplier_id":
            continue
        add(_is_blank(df[col]), col, "Missing", "Value is NULL or empty")

    if table_name == "shipments" and {"supplier_id", "shipment_type"}.issubset(df.columns):
        shipment_type = (
            df["shipment_type"].fillna("").astype(str).str.strip().str.casefold()
        )
        export_types = {"تصدير", "export", "exports"}
        supplier_required = ~shipment_type.isin(export_types)
        add(
            _is_blank(df["supplier_id"]) & supplier_required,
            "supplier_id",
            "Missing",
            "Supplier ID is required for import shipments; it is optional for export shipments"
        )

    # Phone: the specification requires Egyptian mobile validation for
    # customers and employees only. Supplier phones may be international,
    # so do not apply the Egyptian 11-digit rule to suppliers.
    if table_name in {"customers", "employees"} and "phone" in df.columns:
        phone = df["phone"].fillna("").astype(str).str.replace(r"[\s-]", "", regex=True)
        nonblank = ~_is_blank(df["phone"])
        add(nonblank & ~phone.str.fullmatch(r"01[0125]\d{8}"), "phone", "Format",
            "Egyptian mobile must contain 11 digits and start with 010, 011, 012, or 015")

    # Tax ID: 9 digits as required by the specification.
    if table_name == "customers" and "tax_id" in df.columns:
        tax = df["tax_id"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        nonblank = ~_is_blank(df["tax_id"])
        add(nonblank & ~tax.str.fullmatch(r"\d{9}"), "tax_id", "Format", "Tax ID must contain exactly 9 digits")

    # Email format.
    for col in [c for c in df.columns if c.lower() == "email"]:
        email = df[col].fillna("").astype(str).str.strip()
        nonblank = ~_is_blank(df[col])
        add(nonblank & ~email.str.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+"), col, "Format", "Email must have a local part, @, domain, and suffix")

    # HS code length: exactly 8 digits.
    if table_name == "products" and "hs_code" in df.columns:
        hs = df["hs_code"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        nonblank = ~_is_blank(df["hs_code"])
        add(nonblank & ~hs.str.fullmatch(r"\d{8}"), "hs_code", "Format", "Product HS code must contain exactly 8 digits")

    if table_name == "customs_declarations" and "hs_code" in df.columns:
        hs = df["hs_code"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        nonblank = ~_is_blank(df["hs_code"])
        add(nonblank & ~hs.str.fullmatch(r"\d{8}"), "hs_code", "Format", "Customs HS code must contain exactly 8 digits")

    # Numeric values should not be negative for these business measures.
    nonnegative_columns = {
        "shipments": ["quantity", "unit_price_usd", "weight_kg"],
        "invoices": ["amount", "tax_amount", "total_amount"],
        "payments": ["amount"],
        "customs_declarations": ["declared_value", "duty_amount"]
    }
    for col in nonnegative_columns.get(table_name, []):
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            add(numeric.notna() & (numeric < 0), col, "Logic", "Business amount/quantity/weight must not be negative")

    # Dates cannot be in the future for completed historical transactions.
    today = pd.Timestamp.today().normalize()
    for col in [c for c in df.columns if c.lower().endswith(("_date", "_at")) or c.lower() in {"hire_date", "issue_date", "due_date", "payment_date", "release_date"}]:
        parsed = pd.to_datetime(df[col], errors="coerce")
        add(parsed.notna() & (parsed.dt.normalize() > today), col, "Logic", "Date must not be later than today")

    if table_name == "shipments" and {"ship_date", "arrival_date"}.issubset(df.columns):
        ship = pd.to_datetime(df["ship_date"], errors="coerce")
        arrival = pd.to_datetime(df["arrival_date"], errors="coerce")
        add(ship.notna() & arrival.notna() & (arrival < ship), "arrival_date", "Logic", "Arrival date must be on or after ship date")

    if table_name == "invoices" and {"issue_date", "due_date"}.issubset(df.columns):
        issue = pd.to_datetime(df["issue_date"], errors="coerce")
        due = pd.to_datetime(df["due_date"], errors="coerce")
        add(issue.notna() & due.notna() & (due < issue), "due_date", "Logic", "Invoice due date must be on or after issue date")

    # Invoice arithmetic consistency: total_amount should equal amount + tax_amount.
    if table_name == "invoices" and {"amount", "tax_amount", "total_amount"}.issubset(df.columns):
        amount = pd.to_numeric(df["amount"], errors="coerce")
        tax = pd.to_numeric(df["tax_amount"], errors="coerce")
        total = pd.to_numeric(df["total_amount"], errors="coerce")
        complete = amount.notna() & tax.notna() & total.notna()
        add(
            complete & ((amount + tax - total).abs() > 0.01),
            "total_amount",
            "Logic",
            "Invoice total_amount must equal amount + tax_amount (tolerance: 0.01)"
        )

    # Cross-table HS-code consistency:
    # customs_declarations.shipment_id -> shipments.product_id -> products.hs_code.
    if table_name == "customs_declarations" and {"shipment_id", "hs_code"}.issubset(df.columns):
        shipments_df = all_data.get("shipments", pd.DataFrame())
        products_df = all_data.get("products", pd.DataFrame())
        if (
            not shipments_df.empty
            and not products_df.empty
            and {"id", "product_id"}.issubset(shipments_df.columns)
            and {"id", "hs_code"}.issubset(products_df.columns)
        ):
            shipment_product = shipments_df[["id", "product_id"]].dropna(subset=["id"]).drop_duplicates("id")
            product_codes = products_df[["id", "hs_code"]].dropna(subset=["id"]).drop_duplicates("id")
            shipment_product = shipment_product.rename(columns={"id": "shipment_id"})
            product_codes = product_codes.rename(columns={"id": "product_id", "hs_code": "_product_hs_code"})
            expected_codes = shipment_product.merge(product_codes, on="product_id", how="left")
            expected_codes = expected_codes.set_index("shipment_id")["_product_hs_code"]
            linked_product_codes = df["shipment_id"].map(expected_codes)
            actual_codes = df["hs_code"].fillna("").astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
            expected_codes_clean = linked_product_codes.fillna("").astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()
            comparable = actual_codes.ne("") & expected_codes_clean.ne("")
            add(
                comparable & actual_codes.ne(expected_codes_clean),
                "hs_code",
                "Cross-table mismatch",
                "Customs declaration HS code must match the HS code of the product linked to its shipment"
            )

    # Exact duplicates: compare every field except the primary key id.
    duplicate_cols = [c for c in df.columns if c.lower() != "id"]
    if duplicate_cols:
        duplicate_mask = df.duplicated(subset=duplicate_cols, keep=False)
        add(duplicate_mask, "(all columns except id)", "Duplicate", "Exact duplicate across all columns except id")

    # Repeated shipment numbers are a separate business-key check.
    # Exact duplicate pairs are already classified above, so this rule only
    # reports same-number pairs whose non-ID data differs. Each pair is
    # recorded in both directions so both affected records are counted.
    if table_name == "shipments" and "shipment_no" in df.columns:
        for shipment_no, group in df[df["shipment_no"].notna()].groupby("shipment_no", sort=False):
            if len(group) < 2:
                continue
            group_indices = list(group.index)
            for pos, idx in enumerate(group_indices):
                for other_idx in group_indices[pos + 1:]:
                    row_a = df.loc[idx, duplicate_cols]
                    row_b = df.loc[other_idx, duplicate_cols]
                    if row_a.equals(row_b):
                        # Exact duplicate is already reported as "Duplicate".
                        continue

                    desc_a = str(df.at[idx, "cargo_description"]) if "cargo_description" in df.columns and pd.notna(df.at[idx, "cargo_description"]) else ""
                    desc_b = str(df.at[other_idx, "cargo_description"]) if "cargo_description" in df.columns and pd.notna(df.at[other_idx, "cargo_description"]) else ""
                    norm_a = " ".join(desc_a.casefold().split())
                    norm_b = " ".join(desc_b.casefold().split())
                    similarity = round(SequenceMatcher(None, norm_a, norm_b).ratio() * 100, 2) if (norm_a or norm_b) else None
                    similarity_text = f"{similarity:.2f}%" if similarity is not None else "not available"
                    rule = (
                        "Shipment number is shared by different records; "
                        f"cargo-description similarity = {similarity_text}. "
                        "Review both records before deciding whether they are duplicates."
                    )

                    for current_idx, related_idx, current_desc, related_desc in [
                        (idx, other_idx, desc_a, desc_b),
                        (other_idx, idx, desc_b, desc_a),
                    ]:
                        findings.append({
                            "table": table_name,
                            "record_id": ids.loc[current_idx],
                            "column": "shipment_no",
                            "issue_type": "Duplicate Shipment Number",
                            "rule": rule,
                            "value": shipment_no,
                            "related_record_id": ids.loc[related_idx],
                            "similarity_percentage": similarity,
                            "related_value": related_desc,
                        })
                        # Keep the current record's description visible too.
                        findings[-1]["value"] = f"{shipment_no} | {current_desc}"

    return pd.DataFrame(findings, columns=finding_columns)


def calculate_live_quality():
    table_names = get_tables()
    summaries, finding_frames = [], []
    # Load every table first so cross-table rules can safely inspect related data.
    loaded = {table_name: get_live_table_data(table_name) for table_name in table_names}
    for table_name in table_names:
        df = loaded[table_name]
        findings = build_live_quality_findings(table_name, df, loaded)
        finding_frames.append(findings)
        affected = findings["record_id"].nunique() if not findings.empty else 0
        summaries.append({
            "table": table_name,
            "total_records": len(df),
            "records_with_errors": int(affected),
            "error_percentage": round((affected / len(df) * 100), 2) if len(df) else 0.0,
            "error_instances": len(findings)
        })
    all_findings = pd.concat(finding_frames, ignore_index=True) if finding_frames else pd.DataFrame()
    return pd.DataFrame(summaries), all_findings, loaded

# =========================================================
# 4. LOAD REPORTS
# =========================================================

quality_report = load_excel_report(str(QUALITY_FILE))
text_report = load_excel_report(str(TEXT_AI_FILE))
numeric_report = load_excel_report(str(NUMERIC_AI_FILE))
metrics_report = load_excel_report(str(METRICS_FILE))


# =========================================================
# 5. GET SHEETS
# =========================================================

profile = get_sheet(
    quality_report,
    "Database Profile"
)

table_overview = get_sheet(
    quality_report,
    "Table Overview"
)

duplicate_summary = get_sheet(
    quality_report,
    "Exact Duplicates"
)

issue_summary = get_sheet(
    quality_report,
    "Issue Summary"
)

severity_summary = get_sheet(
    quality_report,
    "Severity Summary"
)

near_summary = get_sheet(
    quality_report,
    "Near Duplicate Summary"
)

near_details = get_sheet(
    quality_report,
    "Near Duplicate Details"
)

all_findings = get_sheet(
    quality_report,
    "Combined Record Findings"
)

text_similarity = get_sheet(
    text_report,
    "Similar Descriptions"
)

text_anomalies = get_sheet(
    text_report,
    "AI Anomalies"
)

text_ai_summary = get_sheet(
    text_report,
    "AI Summary"
)

numeric_all = get_sheet(
    numeric_report,
    "All AI Results"
)

numeric_summary = get_sheet(
    numeric_report,
    "AI Summary"
)

overall_score_df = get_sheet(
    metrics_report,
    "Overall Score"
)

table_scores = get_sheet(
    metrics_report,
    "Table Quality Scores"
)

top_columns = get_sheet(
    metrics_report,
    "Top 10 Error Columns"
)

column_breakdown = get_sheet(
    metrics_report,
    "Column Issue Breakdown"
)


# =========================================================
# 6. CHECK REQUIRED REPORTS
# =========================================================

required_reports = {
    "Overall Quality Report": quality_report,
    "Text AI Report": text_report,
    "Numerical AI Report": numeric_report
}

missing_reports = [
    name
    for name, report in required_reports.items()
    if not report
]

if missing_reports:

    st.error("Required reports are missing.")

    for item in missing_reports:
        st.write(f"- {item}")

    st.code(
        f"""
{QUALITY_FILE}
{TEXT_AI_FILE}
{NUMERIC_AI_FILE}
"""
    )

    st.stop()


# =========================================================
# 7. SIDEBAR
# =========================================================

st.sidebar.markdown(
    """
    <div style="padding:12px 0 18px 0;">
        <div style="
            font-size:25px;
            font-weight:800;
            color:#FFFFFF;">
            EgyptTrade<span style="color:#19A7A0;">AI</span>
        </div>
        <div style="
            font-size:12px;
            color:#A8B5C7;
            margin-top:5px;">
            Data Intelligence Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Overview",
        "Live Database Explorer",
        "Data Quality Analysis",
        "Quality Score & Top Columns",
        "Duplicates Analysis",
        "Text AI Analysis",
        "Numerical AI Analysis",
        "Detailed Records",
        "AI Recommendations",
        "Reports & Downloads"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### DATABASE")

if not profile.empty:

    total_records = int(
        safe_sum(profile, "total_records")
    )

    st.sidebar.metric(
        "Total Records",
        number(total_records)
    )

    st.sidebar.metric(
        "Database Tables",
        number(len(profile))
    )

    st.sidebar.metric(
        "Total Columns",
        number(safe_sum(profile, "total_columns"))
    )

st.sidebar.divider()

if st.sidebar.button(
    "↻ Refresh Reports",
    width="stretch"
):

    st.cache_data.clear()
    st.rerun()

st.sidebar.caption(
    "EgyptTradeAI | Local Audit System"
)


# =========================================================
# 8. COMMON HEADER
# =========================================================

st.markdown(
    '<div class="main-title">EgyptTradeAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subtitle">'
    'AI-Powered Data Quality Monitoring & Audit System'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# 9. OVERVIEW
# =========================================================

if page == "Live Database Explorer":

    st.markdown("## Live Database Explorer")
    st.caption("Read-only connection to egypt_trade_db. This page runs SELECT queries only and does not modify the original database.")

    if not DATABASE_MODULE_AVAILABLE:
        st.error("Could not import database.py or one of its dependencies.")
        st.exception(DATABASE_IMPORT_ERROR)
    else:
        try:
            available_tables = get_tables()
            st.success(f"Connected to database. Found {len(available_tables)} tables.")
            expected_tables = ["ports", "employees", "customers", "suppliers", "products", "shipments", "invoices", "payments", "customs_declarations"]
            missing_tables = sorted(set(expected_tables) - set(available_tables))
            if missing_tables:
                st.warning("Missing expected tables: " + ", ".join(missing_tables))
            selected_table = st.selectbox("Choose a table", available_tables, key="live_database_table")
            if selected_table:
                live_df = load_table(selected_table)
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", f"{len(live_df):,}")
                c2.metric("Columns", f"{len(live_df.columns):,}")
                c3.metric("Missing cells", f"{int(live_df.isna().sum().sum()):,}")
                st.dataframe(live_df.head(500), use_container_width=True)
                st.caption("Preview limited to the first 500 rows. Exports include the full selected table.")
                st.download_button("Download table as CSV", data=live_df.to_csv(index=False).encode("utf-8-sig"), file_name=f"{selected_table}.csv", mime="text/csv")
                import io
                excel_buffer = io.BytesIO()
                with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                    live_df.to_excel(writer, index=False, sheet_name=selected_table[:31])
                st.download_button("Download table as Excel", data=excel_buffer.getvalue(), file_name=f"{selected_table}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception as exc:
            st.error("Could not read the database. Check MySQL is running and config.py is correct.")
            st.exception(exc)

if page == "Overview":

    section_title(
        "Executive Overview",
        "A complete snapshot of your Egypt Trade database."
    )

    total_records = int(
        safe_sum(profile, "total_records")
    )

    total_tables = len(profile)

    total_columns_count = int(
        safe_sum(profile, "total_columns")
    )

    missing_cells = int(
        safe_sum(profile, "missing_cells")
    )

    exact_duplicates = int(
        safe_sum(
            duplicate_summary,
            "exact_duplicate_extra_records"
        )
    )

    high_issues = int(
        safe_sum(
            table_overview,
            "high_issue_instances"
        )
    )

    review_issues = int(
        safe_sum(
            table_overview,
            "review_issue_instances"
        )
    )

    near_pairs = int(
        safe_sum(
            near_summary,
            "candidate_pairs"
        )
    )

    text_flags = int(
        (text_anomalies["anomaly_label"] == -1).sum()
    ) if not text_anomalies.empty else 0

    numeric_flags = int(
        (numeric_all["anomaly_label"] == -1).sum()
    ) if not numeric_all.empty else 0

    ai_flags = text_flags + numeric_flags

    score_value = None

    if not overall_score_df.empty:

        score_value = overall_score_df.iloc[0][
            "overall_quality_score"
        ]

    # Quality score panel

    if pd.notna(score_value):

        score_value = float(score_value)

        score_color = (
            TEAL if score_value >= 90
            else GOLD if score_value >= 75
            else RED
        )

        st.markdown(
            f"""
            <div style="
                background:linear-gradient(110deg,#1D3551,#183B4C);
                border:1px solid #31516B;
                border-radius:17px;
                padding:23px;
                margin-bottom:22px;">
                <div style="color:#B8C8D9;font-size:14px;">
                    OVERALL DATA QUALITY SCORE
                </div>
                <div style="
                    color:{score_color};
                    font-size:43px;
                    font-weight:800;
                    margin-top:5px;">
                    {score_value:.2f}
                    <span style="font-size:19px;color:#A8B5C7;">
                        / 100
                    </span>
                </div>
                <div style="color:#A8B5C7;font-size:12px;">
                    Based on available High-severity record-level findings
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.info(
            "Quality score is unavailable. Run quality_metrics.py first."
        )

    # Main cards

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Records",
            number(total_records),
            "Across all database tables"
        )

    with c2:
        metric_card(
            "Database Tables",
            number(total_tables),
            "Connected tables"
        )

    with c3:
        metric_card(
            "Exact Duplicate Rows",
            number(exact_duplicates),
            "Extra duplicate records"
        )

    with c4:
        metric_card(
            "Missing Cells",
            number(missing_cells),
            "Requires business-rule review"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    section_title("Detection Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "High Issue Instances",
        number(high_issues)
    )

    c2.metric(
        "Review Issue Instances",
        number(review_issues)
    )

    c3.metric(
        "Near Duplicate Pairs",
        number(near_pairs)
    )

    c4.metric(
        "AI Anomaly Flags",
        number(ai_flags)
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        section_title("Database Distribution")

        if not profile.empty:

            show_bar(
                profile,
                "table",
                "total_records",
                "Records per Table"
            )

    with right:

        section_title("Issue Severity")

        if not severity_summary.empty:

            show_donut(
                severity_summary,
                "severity",
                "issue_instances",
                "Issue Instances by Severity"
            )

    section_title("Table Quality Overview")

    show_table(table_overview, 360)

    st.info(
        "Review findings and AI anomaly flags are not automatically "
        "confirmed data errors. The original database is not modified."
    )


# =========================================================
# 10. DATA QUALITY ANALYSIS
# =========================================================

elif page == "Data Quality Analysis":

    section_title(
        "Data Quality Analysis",
        "Live validation of the nine MySQL tables. All checks are read-only."
    )

    if not DATABASE_MODULE_AVAILABLE:
        st.error("Database module is unavailable. Check database.py and its dependencies.")
    else:
        try:
            with st.spinner("Reading database tables and checking data quality..."):
                live_summary, live_findings, live_data = calculate_live_quality()

            st.success(f"Live analysis completed for {len(live_summary)} tables.")
            total_records = int(live_summary["total_records"].sum()) if not live_summary.empty else 0
            total_affected = int(live_summary["records_with_errors"].sum()) if not live_summary.empty else 0
            overall_pct = (total_affected / total_records * 100) if total_records else 0
            total_instances = len(live_findings)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Records", f"{total_records:,}")
            m2.metric("Records with Findings", f"{total_affected:,}")
            m3.metric("Affected Record Rate", f"{overall_pct:.2f}%")
            m4.metric("Finding Instances", f"{total_instances:,}")

            st.caption("Affected Record Rate = distinct records with at least one finding ÷ total records × 100. A record with multiple findings is counted once in its table.")

            section_title("Quality Summary by Table")
            st.dataframe(live_summary, use_container_width=True, hide_index=True)
            st.download_button(
                "Download quality summary (CSV)",
                live_summary.to_csv(index=False).encode("utf-8-sig"),
                "live_quality_summary.csv", "text/csv"
            )

            if not live_findings.empty:
                section_title("Findings by Error Type")
                type_summary = live_findings.groupby("issue_type", as_index=False).size().rename(columns={"size": "finding_instances"})
                fig = px.bar(type_summary, x="issue_type", y="finding_instances", color="issue_type", title="Finding Instances by Type")
                st.plotly_chart(fig, use_container_width=True)

                section_title("Filter and Review Findings")
                type_options = ["All"] + sorted(live_findings["issue_type"].dropna().unique().tolist())
                table_options = ["All"] + sorted(live_findings["table"].dropna().unique().tolist())
                f1, f2 = st.columns(2)
                chosen_type = f1.selectbox("Error type", type_options)
                chosen_table = f2.selectbox("Database table", table_options)
                filtered = live_findings.copy()
                if chosen_type != "All":
                    filtered = filtered[filtered["issue_type"] == chosen_type]
                if chosen_table != "All":
                    filtered = filtered[filtered["table"] == chosen_table]
                st.metric("Matching findings", f"{len(filtered):,}")
                st.dataframe(filtered.head(1000), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download detailed findings (CSV)",
                    filtered.to_csv(index=False).encode("utf-8-sig"),
                    "live_quality_findings.csv", "text/csv"
                )

                section_title("Examples (up to 10 per error type and table)")
                for (tbl, typ), group in filtered.groupby(["table", "issue_type"]):
                    with st.expander(f"{tbl} — {typ} ({len(group):,} findings)"):
                        st.dataframe(group.head(10), use_container_width=True, hide_index=True)
            else:
                st.info("No findings were detected by the currently implemented validation rules.")

            section_title("Validation Rules and Thresholds")
            rules = pd.DataFrame([
                ["Missing", "NULL or empty string in non-ID columns; shipments.supplier_id is required for imports but optional for exports"],
                ["Phone format", "For customers/employees only: exactly 11 digits; prefix 010, 011, 012, or 015. Supplier phones are not forced into an Egyptian format."],
                ["Tax ID format", "customers.tax_id must contain exactly 9 digits"],
                ["Email format", "Non-empty email must match a basic name@domain.suffix pattern"],
                ["HS code format", "products.hs_code and customs_declarations.hs_code must contain exactly 8 digits"],
                ["Logic", "Specified quantities/weights/amounts must be non-negative; date fields must not be future-dated"],
                ["Date consistency", "Shipment arrival_date >= ship_date; invoice due_date >= issue_date"],
                ["Invoice total consistency", "invoices.total_amount must equal amount + tax_amount (tolerance: 0.01)"],
                ["Cross-table HS code", "customs_declarations.hs_code must match products.hs_code through shipment_id -> shipments.product_id"],
                ["Exact duplicate", "All columns match except id; reported separately from repeated shipment numbers"],
                ["Duplicate shipment number", "For shipments, the same shipment_no appears on different records; cargo-description similarity is shown as a review aid, not proof of duplication"],
            ], columns=["Check", "Rule / Threshold"])
            st.dataframe(rules, use_container_width=True, hide_index=True)
            st.warning("This live pass separates exact duplicate rows from repeated shipment numbers. Cargo-description similarity is a review aid only; it does not confirm that two shipments are the same. Spelling correction suggestions and general fuzzy duplicates remain separate requirements. No data is written to MySQL.")

        except Exception as exc:
            st.error("Live quality analysis could not be completed. Check the MySQL connection and table permissions.")
            st.exception(exc)


# =========================================================
# 11. QUALITY SCORE AND TOP COLUMNS
# =========================================================

elif page == "Quality Score & Top Columns":

    section_title(
        "Data Quality Performance",
        "Quality scoring and the most affected database columns."
    )

    if overall_score_df.empty or table_scores.empty:

        st.warning(
            "Quality metrics report not found. "
            "Run: python quality/quality_metrics.py"
        )

    else:

        score_row = overall_score_df.iloc[0]

        score = score_row["overall_quality_score"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Overall Quality Score",
            f"{score:.2f}/100" if pd.notna(score) else "N/A"
        )

        c2.metric(
            "Evaluated Records",
            number(score_row["evaluated_records"])
        )

        c3.metric(
            "High Affected Records",
            number(score_row["unique_high_affected_records"])
        )

        c4.metric(
            "Evaluation Coverage",
            f'{score_row["evaluation_coverage_percentage"]:.2f}%'
        )

        st.divider()

        section_title("Quality Score by Table")

        evaluated_scores = table_scores[
            table_scores["data_quality_score"].notna()
        ].copy()

        if not evaluated_scores.empty:

            fig = px.bar(
                evaluated_scores.sort_values(
                    "data_quality_score"
                ),
                x="data_quality_score",
                y="table",
                orientation="h",
                color="data_quality_score",
                color_continuous_scale=[
                    "#E46B70",
                    "#E5AD55",
                    "#19A7A0"
                ],
                range_color=[0, 100],
                title="Data Quality Score by Table",
                template="plotly_dark"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#DCE6F1",
                xaxis_range=[0, 100],
                margin=dict(l=10, r=10, t=55, b=10)
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        show_table(table_scores, 350)

        if "table" in table_scores.columns and "data_quality_score" in table_scores.columns:
            not_evaluated = table_scores.loc[
                table_scores["data_quality_score"].isna(), "table"
            ].dropna().tolist()
            if not_evaluated:
                st.caption(
                    "Not evaluated: " + ", ".join(not_evaluated) +
                    ". No record-level High-severity coverage was available "
                    "to calculate a comparable score."
                )

        st.info(
            "Provisional scoring formula: 100 × (1 − unique High-severity "
            "affected records / evaluated records). "
            "Review findings are not deducted. Tables without "
            "record-level findings are marked Not Evaluated."
        )

        st.divider()

        section_title(
            "Top 10 Error Columns",
            "Ranked by High-severity affected records, then total affected records."
        )

        if not top_columns.empty:

            if "column" in top_columns.columns:
                chart_columns = top_columns.sort_values(
                    "unique_affected_records"
                ).copy()
                fig = px.bar(
                    chart_columns,
                    x="unique_affected_records",
                    y="column",
                    orientation="h",
                    color="high_affected_records",
                    hover_data=[
                        col for col in ["table", "issue_type", "issue_instances"]
                        if col in chart_columns.columns
                    ],
                    color_continuous_scale=["#3678B7", "#19A7A0"],
                    title="Top 10 Most Affected Columns",
                    template="plotly_dark"
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#DCE6F1",
                    margin=dict(l=15, r=15, t=55, b=15),
                    xaxis_title="Unique Affected Records",
                    yaxis_title="Database Column"
                )
                st.plotly_chart(fig, width="stretch")
            else:
                show_bar(
                    top_columns.sort_values("unique_affected_records"),
                    "unique_affected_records",
                    "table",
                    "Top Affected Columns",
                    color="high_affected_records",
                    orientation="h"
                )

            show_table(top_columns, 400)

        else:

            st.info(
                "Top columns report is not available."
            )

        st.divider()

        section_title("Column Issue Breakdown")

        if not column_breakdown.empty:

            selected_column_table = st.selectbox(
                "Filter by Table",
                ["All Tables"] + sorted(
                    column_breakdown["table"].dropna().unique().tolist()
                )
            )

            if selected_column_table == "All Tables":

                filtered_breakdown = column_breakdown

            else:

                filtered_breakdown = column_breakdown[
                    column_breakdown["table"] == selected_column_table
                ]

            show_table(filtered_breakdown, 400)

        else:

            st.info("Column breakdown is unavailable.")


# =========================================================
# 12. DUPLICATES ANALYSIS
# =========================================================

elif page == "Duplicates Analysis":

    section_title(
        "Duplicate Records Analysis",
        "Exact duplicates and potential near-duplicate candidates."
    )

    exact_count = int(
        safe_sum(
            duplicate_summary,
            "exact_duplicate_extra_records"
        )
    )

    near_count = int(
        safe_sum(
            near_summary,
            "candidate_pairs"
        )
    )

    near_records_count = int(
        safe_sum(near_summary, "unique_records_in_pairs")
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Exact Duplicate Extra Rows",
        number(exact_count)
    )

    c2.metric(
        "Near-Duplicate Candidate Pairs",
        number(near_count)
    )

    c3.metric(
        "Records in Candidate Pairs",
        number(near_records_count)
    )

    st.divider()

    section_title("Exact Duplicates by Table")

    show_bar(
        duplicate_summary,
        "table",
        "exact_duplicate_extra_records",
        "Exact Duplicate Extra Records"
    )

    show_table(duplicate_summary, 350)

    st.divider()

    section_title("Near Duplicate Summary")

    show_table(near_summary, 250)

    section_title("Near Duplicate Candidates")

    if not near_details.empty:

        if "table" in near_details.columns:
            near_tables = sorted(
                near_details["table"].dropna().unique().tolist()
            )
            selected_near_table = st.selectbox(
                "Filter Candidates by Table",
                ["All"] + near_tables,
                key="near_duplicate_table_filter"
            )
            filtered_near = (
                near_details[near_details["table"] == selected_near_table]
                if selected_near_table != "All" else near_details.copy()
            )
        else:
            filtered_near = near_details.copy()

        show_table(filtered_near, 450)

        st.divider()
        section_title(
            "AI-Assisted Pair Comparison",
            "Choose a candidate pair to receive an automatic explanation of its similarities and differences."
        )

        # Identify available record-pair IDs across the different table reports.
        pair_id_columns = [
            ("record_id_1", "record_id_2"),
            ("record_1_id", "record_2_id"),
            ("customer_id_1", "customer_id_2"),
            ("employee_id_1", "employee_id_2"),
            ("supplier_id_1", "supplier_id_2"),
            ("product_id_1", "product_id_2")
        ]
        id_pair = next(
            ((a, b) for a, b in pair_id_columns
             if a in filtered_near.columns and b in filtered_near.columns),
            None
        )

        if id_pair and not filtered_near.empty:
            id1_col, id2_col = id_pair
            pair_options = filtered_near.reset_index(drop=True).copy()

            def _display_value(value):
                if pd.isna(value):
                    return "(missing)"
                return str(value)

            labels = []
            for _, candidate in pair_options.iterrows():
                table_name = candidate.get("table", "record")
                labels.append(
                    f"{table_name} | ID { _display_value(candidate[id1_col]) }"
                    f" ↔ ID { _display_value(candidate[id2_col]) }"
                )

            selected_pair_index = st.selectbox(
                "Select a pair to analyze",
                options=list(range(len(labels))),
                format_func=lambda i: labels[i],
                key="near_duplicate_pair_selector"
            )
            selected_pair = pair_options.iloc[selected_pair_index]

            # Build field-by-field comparisons from paired columns ending in _1 and _2.
            comparison_rows = []
            matched_fields = []
            different_fields = []
            ignored = {id1_col, id2_col}
            for col in pair_options.columns:
                if col in ignored or not col.endswith("_1"):
                    continue
                other_col = col[:-2] + "_2"
                if other_col not in pair_options.columns:
                    continue
                left_value = selected_pair.get(col)
                right_value = selected_pair.get(other_col)
                left_missing = pd.isna(left_value)
                right_missing = pd.isna(right_value)
                if left_missing and right_missing:
                    continue
                same = (
                    left_missing and right_missing
                ) or (
                    not left_missing and not right_missing
                    and str(left_value).strip().casefold() == str(right_value).strip().casefold()
                )
                field_name = col[:-2].replace("_", " ").title()
                status = "Matched" if same else "Different"
                comparison_rows.append({
                    "Field": field_name,
                    "Record 1": _display_value(left_value),
                    "Record 2": _display_value(right_value),
                    "Comparison": status
                })
                (matched_fields if same else different_fields).append(field_name)

            # Some candidate reports provide explicit match/conflict indicators.
            explicit_match = []
            explicit_conflict = []
            for col in ["matched_fields", "matched_identifiers", "matched_identifiers"]:
                value = selected_pair.get(col)
                if value is not None and not pd.isna(value) and str(value).strip():
                    explicit_match.append(str(value))
            for col in ["conflicting_identifiers", "different_columns", "reasons"]:
                value = selected_pair.get(col)
                if value is not None and not pd.isna(value) and str(value).strip():
                    explicit_conflict.append(str(value))

            score_value = None
            for score_col in ["similarity_percentage", "similarity_score", "confidence_score", "name_similarity"]:
                value = selected_pair.get(score_col)
                if value is not None and not pd.isna(value):
                    try:
                        score_value = float(value)
                        if score_value <= 1:
                            score_value *= 100
                        break
                    except (TypeError, ValueError):
                        pass

            m1, m2, m3 = st.columns(3)
            m1.metric("Matched Fields", len(matched_fields))
            m2.metric("Different Fields", len(different_fields))
            m3.metric("Similarity / Confidence", f"{score_value:.1f}%" if score_value is not None else "Not provided")

            st.markdown("#### AI Comparison Summary")
            table_label = str(selected_pair.get("table", "records"))
            if matched_fields and different_fields:
                summary_text = (
                    f"The selected {table_label} pair shares {len(matched_fields)} matching field(s), "
                    f"while {len(different_fields)} field(s) differ. "
                    f"The matching values support treating these records as potential near-duplicates, "
                    f"but the differences need to be checked before deciding whether they represent the same entity."
                )
            elif matched_fields:
                summary_text = (
                    f"The selected {table_label} pair has matching values in the compared fields. "
                    "This is a strong duplicate candidate, but verify the original source before merging records."
                )
            elif different_fields:
                summary_text = (
                    f"The selected {table_label} pair differs across the compared fields. "
                    "The available comparison does not provide enough matching evidence to confirm duplication."
                )
            else:
                summary_text = (
                    "The report does not contain paired field values for a detailed comparison. "
                    "Use the candidate reasons and matching indicators below as the available evidence."
                )

            st.info(summary_text)

            if explicit_match:
                st.markdown("**Matching evidence from the detection report**")
                st.write(" · ".join(dict.fromkeys(explicit_match)))
            if explicit_conflict:
                st.markdown("**Differences / review notes from the detection report**")
                st.write(" · ".join(dict.fromkeys(explicit_conflict)))

            if comparison_rows:
                st.markdown("#### Field-by-field comparison")
                comparison_df = pd.DataFrame(comparison_rows)
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            else:
                st.warning(
                    "The selected pair has no paired value columns in this report, "
                    "so a field-by-field comparison cannot be displayed for it."
                )

            st.caption(
                "This is an AI-assisted, rule-based explanation generated from the stored comparison fields "
                "and similarity indicators. It is a review aid, not proof that the records are duplicates."
            )
        else:
            st.info("The near-duplicate report does not include recognizable pair ID columns for selection.")

    else:
        st.info("No near duplicate details available.")

    st.warning(
        "Near-duplicate candidates require validation before merging or deleting records."
    )


# =========================================================
# 13. TEXT AI ANALYSIS
# =========================================================

elif page == "Text AI Analysis":

    section_title(
        "AI Text Analysis",
        "TF-IDF character n-grams, Cosine Similarity and Isolation Forest."
    )

    text_count = len(text_anomalies)

    text_flags = int(
        (text_anomalies["anomaly_label"] == -1).sum()
    ) if not text_anomalies.empty else 0

    similar_count = len(text_similarity)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Analyzed Descriptions",
        number(text_count)
    )

    c2.metric(
        "Similar Description Pairs",
        number(similar_count)
    )

    c3.metric(
        "AI Anomaly Flags",
        number(text_flags)
    )

    st.divider()

    section_title("AI Text Summary")

    show_table(text_ai_summary, 250)

    st.divider()

    section_title("Description Similarity Analysis")

    threshold = st.slider(
        "Minimum Cosine Similarity (%)",
        min_value=0,
        max_value=100,
        value=70,
        step=5
    )

    if not text_similarity.empty:

        filtered_similarity = text_similarity[
            pd.to_numeric(
                text_similarity["cosine_similarity_percentage"],
                errors="coerce"
            ) >= threshold
        ].copy()

        st.metric(
            "Pairs Above Threshold",
            number(len(filtered_similarity))
        )

        show_table(
            filtered_similarity.sort_values(
                "cosine_similarity_percentage",
                ascending=False
            ),
            400
        )

    else:

        st.info("No similar descriptions found.")

    st.divider()

    section_title("Suspicious Shipment Descriptions")

    if not text_anomalies.empty:

        suspicious = text_anomalies[
            text_anomalies["anomaly_label"] == -1
        ].copy()

        if "anomaly_score" in suspicious.columns:

            suspicious = suspicious.sort_values(
                "anomaly_score",
                ascending=False
            )

        show_table(suspicious, 400)

    else:

        st.info("No text anomalies available.")

    st.info(
        "Interpretation: Isolation Forest labels -1 as an outlier candidate "
        "and 1 as an inlier. The model score is not a probability or a "
        "confirmed error rate. Each flagged description requires human review."
    )

    st.caption(
        "The similarity slider filters the existing calculated pairs. "
        "It does not retrain the text model. The summary count is the total "
        "number of stored candidate pairs; the slider count is the number "
        "that meet the selected threshold."
    )


# =========================================================
# 14. NUMERICAL AI ANALYSIS
# =========================================================

elif page == "Numerical AI Analysis":

    section_title(
        "Numerical AI Anomaly Detection",
        "Isolation Forest analysis for shipments, invoices and payments."
    )

    if numeric_all.empty:

        st.warning("Numerical AI report is unavailable.")

    else:

        total_analyzed = len(numeric_all)

        total_flags = int(
            (numeric_all["anomaly_label"] == -1).sum()
        )

        percentage = (
            total_flags / total_analyzed * 100
            if total_analyzed else 0
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Analyzed Records",
            number(total_analyzed)
        )

        c2.metric(
            "AI Anomaly Flags",
            number(total_flags)
        )

        c3.metric(
            "Anomaly Percentage",
            f"{percentage:.2f}%"
        )

        st.divider()

        section_title("Anomaly Summary")

        show_table(numeric_summary, 300)

        if not numeric_summary.empty and {"record_type", "analysis_group", "total_records"}.issubset(numeric_summary.columns):
            small_groups = numeric_summary[
                (pd.to_numeric(numeric_summary["total_records"], errors="coerce") < 30) &
                (numeric_summary["analysis_group"].astype(str).str.upper().isin(["US$", "USD", "EUR", "EGP"]))
            ]
            if not small_groups.empty:
                st.warning(
                    "Some currency groups contain fewer than 30 records. "
                    "Their anomaly counts are descriptive only and should "
                    "not be treated as reliable evidence that the group is clean."
                )

        section_title("Anomalies by Record Type")

        if not numeric_summary.empty:

            show_bar(
                numeric_summary,
                "analysis_group",
                "anomaly_records",
                "Anomaly Flags by Group",
                color="record_type"
            )

        st.divider()

        section_title("Detailed AI Results")

        record_types = sorted(
            numeric_all["record_type"].dropna().unique().tolist()
        )

        selected_type = st.selectbox(
            "Record Type",
            ["All"] + record_types
        )

        selected_status = st.selectbox(
            "AI Status",
            [
                "All Records",
                "Suspicious Only",
                "Normal Only"
            ]
        )

        filtered_numeric = numeric_all.copy()

        if selected_type != "All":

            filtered_numeric = filtered_numeric[
                filtered_numeric["record_type"] == selected_type
            ]

        if selected_status == "Suspicious Only":

            filtered_numeric = filtered_numeric[
                filtered_numeric["anomaly_label"] == -1
            ]

        elif selected_status == "Normal Only":

            filtered_numeric = filtered_numeric[
                filtered_numeric["anomaly_label"] == 1
            ]

        st.metric(
            "Matching Records",
            number(len(filtered_numeric))
        )

        numeric_display = filtered_numeric.copy()
        if "anomaly_label" in numeric_display.columns:
            numeric_display["AI Interpretation"] = numeric_display["anomaly_label"].map(
                {-1: "Anomaly candidate — review", 1: "Normal pattern"}
            ).fillna("Unknown label")

        show_table(numeric_display, 450)

        st.caption(
            "Isolation Forest convention used here: -1 = anomaly candidate; "
            "1 = normal/inlier. The anomaly score is model-specific and is "
            "not a probability."
        )

    st.info(
        "AI anomaly flags indicate unusual numerical patterns, "
        "not confirmed financial or operational errors. The contamination "
        "setting controls the expected outlier proportion during model fitting; "
        "it is not model accuracy."
    )


# =========================================================
# 15. DETAILED RECORDS
# =========================================================

elif page == "Detailed Records":

    section_title(
        "Detailed Quality Findings",
        "Search, filter and inspect individual records."
    )

    if all_findings.empty:

        st.warning("No detailed findings available.")

    else:

        available_tables = sorted(
            all_findings["table"].dropna().unique().tolist()
        )

        selected_table = st.selectbox(
            "Database Table",
            ["All Tables"] + available_tables
        )

        filtered = all_findings.copy()

        if selected_table != "All Tables":

            filtered = filtered[
                filtered["table"] == selected_table
            ]

        if "severity" in filtered.columns:

            severities = sorted(
                filtered["severity"].dropna().unique().tolist()
            )

            selected_severity = st.selectbox(
                "Severity",
                ["All"] + severities
            )

            if selected_severity != "All":

                filtered = filtered[
                    filtered["severity"] == selected_severity
                ]

        if "issue_type" in filtered.columns:

            issue_types = sorted(
                filtered["issue_type"].dropna().unique().tolist()
            )

            selected_issue = st.selectbox(
                "Issue Type",
                ["All"] + issue_types
            )

            if selected_issue != "All":

                filtered = filtered[
                    filtered["issue_type"] == selected_issue
                ]

        search_value = st.text_input(
            "Search Record ID, Issue, Column or Value"
        )

        if search_value:

            search_columns = [
                col for col in [
                    "record_id",
                    "issue_type",
                    "description",
                    "column",
                    "value"
                ]
                if col in filtered.columns
            ]

            mask = pd.Series(
                False,
                index=filtered.index
            )

            for col in search_columns:

                mask |= (
                    filtered[col]
                    .astype(str)
                    .str.contains(
                        search_value,
                        case=False,
                        na=False
                    )
                )

            filtered = filtered[mask]

        c1, c2 = st.columns(2)

        c1.metric(
            "Matching Findings",
            number(len(filtered))
        )

        c2.metric(
            "Unique Records",
            number(filtered["record_id"].nunique())
            if "record_id" in filtered.columns else "N/A"
        )

        show_table(filtered, 500)

        csv_data = filtered.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Filtered Findings CSV",
            data=csv_data,
            file_name="filtered_quality_findings.csv",
            mime="text/csv",
            width="stretch"
        )


# =========================================================
# 16. AI RECOMMENDATIONS
# =========================================================

elif page == "AI Recommendations":

    section_title(
        "Data Cleaning Recommendations",
        "Review suggested actions based on detected data quality findings."
    )

    if all_findings.empty:

        st.info("No findings are available for recommendations.")

    else:

        if "recommendation" in all_findings.columns:

            recommendations = all_findings.copy()

            recommendations["recommendation"] = (
                recommendations["recommendation"]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            recommendations = recommendations[
                recommendations["recommendation"] != ""
            ].copy()

            if not recommendations.empty:

                st.metric(
                    "Findings with Existing Recommendations",
                    number(len(recommendations))
                )

                if "table" in recommendations.columns:

                    tables = sorted(
                        recommendations["table"]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    selected_rec_table = st.selectbox(
                        "Filter Recommendations by Table",
                        ["All Tables"] + tables
                    )

                    if selected_rec_table != "All Tables":

                        recommendations = recommendations[
                            recommendations["table"] == selected_rec_table
                        ]

                show_table(recommendations, 450)

            else:

                st.info(
                    "No explicit recommendation text was found "
                    "in the current findings report."
                )

        else:

            st.info(
                "The combined findings report does not contain "
                "a recommendation column."
            )

        st.divider()

        section_title("Recommended Review Priorities")

        priority_items = [
            (
                "Invoice Number",
                "Review repeated invoice numbers and confirm "
                "whether they represent duplicate invoices."
            ),
            (
                "Financial Totals",
                "Reconcile invoice amount, tax and total amount "
                "against the underlying transaction."
            ),
            (
                "Shipment Weight",
                "Review negative or implausible shipment weights."
            ),
            (
                "Contact Information",
                "Validate customer and supplier phone numbers and emails."
            ),
            (
                "HS Codes",
                "Check HS code length and consistency with product records."
            )
        ]

        for title, description in priority_items:

            with st.expander(title):

                st.write(description)

        st.warning(
            "These are review recommendations, not automatic corrections. "
            "No source database values are changed."
        )


# =========================================================
# 17. REPORTS AND DOWNLOADS
# =========================================================

elif page == "Reports & Downloads":

    section_title(
        "Reports & Downloads",
        "Download generated audit and AI analysis reports."
    )

    st.markdown("### Data Quality")

    download_report(
        QUALITY_FILE,
        "Download Overall Quality Report"
    )

    download_report(
        METRICS_FILE,
        "Download Quality Metrics Report"
    )

    st.divider()

    st.markdown("### AI Text Analysis")

    download_report(
        TEXT_AI_FILE,
        "Download Text AI Report"
    )

    st.divider()

    st.markdown("### Numerical AI Analysis")

    download_report(
        NUMERIC_AI_FILE,
        "Download Numerical AI Report"
    )

    st.divider()

    st.info(
        "These reports contain the latest saved analysis results. "
        "Run the relevant Python analysis scripts and refresh the "
        "dashboard to display updated results."
    )


# =========================================================
# 18. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <b style="color:#19A7A0;">EgyptTradeAI</b>
        &nbsp; | &nbsp;
        AI-Powered Data Quality Monitoring & Audit System
        <br>
        Read-only analysis • Explainable findings • Human-reviewed corrections
    </div>
    """,
    unsafe_allow_html=True
)