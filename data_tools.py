# -*- coding: utf-8 -*-
"""Exact database answers for the AI Assistant (v6).

The small local model must never *guess* numbers. Questions about missing values,
duplicates, row counts, columns and numeric statistics are answered here with pandas
on the real tables. The LLM is only used for questions these tools cannot answer.
"""
from __future__ import annotations

import re
import pandas as pd

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")


def norm_ar(text: str) -> str:
    text = _DIACRITICS.sub("", str(text or "").casefold())
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ة", "ه"), ("ى", "ي")):
        text = text.replace(a, b)
    return text


INTENTS = {
    "missing": ["مفقود", "ناقص", "فارغ", "فاضي", "null", "nan", "missing", "empty", "بدون قيمه", "مش موجود"],
    "duplicates": ["مكرر", "تكرار", "متكرر", "duplicate", "dupl"],
    "count": ["عدد السجلات", "عدد الصفوف", "كام سجل", "كم سجل", "how many rows", "row count", "عدد الريكورد"],
    "columns": ["اسماء الاعمده", "الاعمده", "اعمده", "columns", "schema", "هيكل"],
    "stats": ["احصاء", "متوسط", "اقصي", "اعلي قيمه", "ادني", "average", "mean", "max", "min", "statistics", "describe"],
}
BUSINESS_KEYS = {"shipments": "shipment_no", "invoices": "invoice_no", "customs_declarations": "declaration_no"}


def detect_intent(question: str) -> str | None:
    q = norm_ar(question)
    for intent in ("missing", "duplicates", "stats", "count", "columns"):
        if any(norm_ar(word) in q for word in INTENTS[intent]):
            return intent
    return None


def detect_tables(question: str, tables: list[str], ar_names: dict) -> list[str]:
    q = norm_ar(question)
    found = []
    for t in tables:
        names = {t, t.rstrip("s"), t.replace("_", " ")}
        ar = norm_ar(ar_names.get(t, ""))
        if ar:
            names |= {ar, ar.removeprefix("ال")}
        if any(n and norm_ar(n) in q for n in names):
            found.append(t)
    return found


def _blank_mask(series: pd.Series) -> pd.Series:
    mask = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        mask |= series.astype(str).str.strip().isin(["", "None", "nan", "NaN", "NULL", "null"])
    return mask


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def missing_report(t: str, df: pd.DataFrame, ar: str = "") -> tuple[str, pd.DataFrame]:
    total = len(df)
    rows = []
    for col in df.columns:
        n = int(_blank_mask(df[col]).sum())
        rows.append({"العمود": col, "القيم المفقودة": n, "النسبة %": round(n / total * 100, 2) if total else 0.0})
    table = pd.DataFrame(rows).sort_values("القيم المفقودة", ascending=False)
    bad = table[table["القيم المفقودة"] > 0]
    title = f"`{t}`" + (f" ({ar})" if ar else "")
    if bad.empty:
        text = (f"**الخلاصة:** لا توجد قيم مفقودة في جدول {title}؛ "
                f"تم فحص {len(df.columns)} عمودًا و{total:,} سجلًا.")
    else:
        text = (f"**الخلاصة:** نعم، يوجد **{int(bad['القيم المفقودة'].sum()):,}** قيمة مفقودة في جدول {title} "
                f"موزعة على **{len(bad)}** عمود من أصل {len(df.columns)} (إجمالي السجلات {total:,}).\n\n"
                f"### الأعمدة التي بها قيم مفقودة\n{md_table(bad)}\n\n"
                f"باقي الأعمدة ({len(df.columns) - len(bad)}) مكتملة.\n\n"
                "_القيمة المفقودة = NULL أو نص فارغ._")
    return text, table


def duplicates_report(t: str, df: pd.DataFrame, ar: str = "") -> tuple[str, pd.DataFrame]:
    cols = [c for c in df.columns if c.lower() != "id"]
    dup_mask = df.duplicated(subset=cols, keep=False) if cols else pd.Series(False, index=df.index)
    n_rows = int(dup_mask.sum())
    extra = int(df.duplicated(subset=cols, keep="first").sum()) if cols else 0
    title = f"`{t}`" + (f" ({ar})" if ar else "")
    parts = [f"**الخلاصة:** جدول {title} فيه **{n_rows:,}** سجل داخل مجموعات تكرار كامل "
             f"(كل الأعمدة متطابقة ما عدا id)، أي **{extra:,}** نسخة زائدة."]
    key = BUSINESS_KEYS.get(t)
    if key and key in df.columns:
        keys = df[key][~_blank_mask(df[key])]
        repeated = keys[keys.duplicated(keep=False)]
        parts.append(f"\n- المفتاح التجاري `{key}`: **{repeated.nunique():,}** قيمة متكررة "
                     f"في **{len(repeated):,}** سجل (مؤشر للمراجعة وليس دليل تكرار).")
    sample = df[dup_mask].sort_values(cols[:3]).head(10) if n_rows else pd.DataFrame()
    return "\n".join(parts), sample


def count_report(t: str, df: pd.DataFrame, ar: str = "") -> tuple[str, pd.DataFrame]:
    return (f"**الخلاصة:** جدول `{t}`" + (f" ({ar})" if ar else "")
            + f" يحتوي على **{len(df):,}** سجل و**{len(df.columns)}** عمود.", pd.DataFrame())


def columns_report(t: str, df: pd.DataFrame, ar: str = "") -> tuple[str, pd.DataFrame]:
    table = pd.DataFrame({
        "العمود": df.columns,
        "النوع": [str(df[c].dtype) for c in df.columns],
        "قيم غير فارغة": [int((~_blank_mask(df[c])).sum()) for c in df.columns],
        "قيم مختلفة": [int(df[c].nunique()) for c in df.columns],
    })
    return f"**الخلاصة:** جدول `{t}` فيه {len(df.columns)} عمود:\n\n{md_table(table)}", table


def stats_report(t: str, df: pd.DataFrame, ar: str = "") -> tuple[str, pd.DataFrame]:
    num = df.select_dtypes("number").drop(columns=[c for c in df.columns if c.lower() == "id" or c.endswith("_id")],
                                           errors="ignore")
    if num.empty:
        return f"**الخلاصة:** لا توجد أعمدة رقمية في جدول `{t}`.", pd.DataFrame()
    table = num.describe().T[["count", "mean", "min", "max"]].round(2).reset_index()
    table.columns = ["العمود", "العدد", "المتوسط", "الأدنى", "الأعلى"]
    return f"**الخلاصة:** إحصاءات الأعمدة الرقمية في `{t}`:\n\n{md_table(table)}", table


REPORTS = {"missing": missing_report, "duplicates": duplicates_report, "count": count_report,
           "columns": columns_report, "stats": stats_report}


def route(question: str, data: dict, ar_names: dict) -> str | None:
    """Return an exact Markdown answer, or None if the question needs the LLM."""
    intent = detect_intent(question)
    if intent is None:
        return None
    tables = detect_tables(question, list(data), ar_names)
    if not tables:
        if intent not in ("missing", "duplicates", "count"):
            return None
        # No table named: give a short overview across all tables.
        rows = []
        for t, df in data.items():
            if intent == "missing":
                value = int(sum(_blank_mask(df[c]).sum() for c in df.columns))
            elif intent == "duplicates":
                cols = [c for c in df.columns if c.lower() != "id"]
                value = int(df.duplicated(subset=cols, keep="first").sum()) if cols else 0
            else:
                value = len(df)
            rows.append({"الجدول": t, "الاسم": ar_names.get(t, ""), "العدد": value})
        label = {"missing": "القيم المفقودة", "duplicates": "النسخ المكررة الزائدة", "count": "السجلات"}[intent]
        table = pd.DataFrame(rows).sort_values("العدد", ascending=False)
        return (f"**الخلاصة:** عدد {label} في كل جدول. لتفاصيل الأعمدة اذكري اسم الجدول في السؤال.\n\n"
                + md_table(table))
    return "\n\n---\n\n".join(REPORTS[intent](t, data[t], ar_names.get(t, ""))[0] for t in tables)


def profile_context(data: dict) -> str:
    """Compact per-table facts given to the LLM so it never claims data is complete when it is not."""
    lines = []
    for t, df in data.items():
        missing = {c: int(_blank_mask(df[c]).sum()) for c in df.columns}
        missing = {c: n for c, n in missing.items() if n}
        miss_txt = ", ".join(f"{c}={n} ({n / len(df) * 100:.1f}%)" for c, n in missing.items()) if len(df) else ""
        lines.append(f"- {t}: {len(df)} سجل؛ الأعمدة: {', '.join(map(str, df.columns))}؛ "
                     f"القيم المفقودة: {miss_txt or 'لا يوجد'}")
    return "\n".join(lines)
