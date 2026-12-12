# -*- coding: utf-8 -*-
"""EgyptTradeAI V14 - read-only data quality, duplicate detection and audit."""
from __future__ import annotations
import io, re, itertools, unicodedata, math, os, json, time
from datetime import date
from difflib import SequenceMatcher
import pandas as pd
try:
    from rapidfuzz import process as rf_process
    from rapidfuzz.distance import Levenshtein as RFLevenshtein, JaroWinkler as RFJaroWinkler
    RAPIDFUZZ_AVAILABLE = True
except Exception:
    rf_process = RFLevenshtein = RFJaroWinkler = None
    RAPIDFUZZ_AVAILABLE = False
import streamlit as st
import plotly.express as px

try:
    from database import get_tables, load_table
    DB_IMPORT_ERROR = None
except Exception as exc:
    get_tables = load_table = None
    DB_IMPORT_ERROR = exc

EXPECTED_TABLES = ["ports","employees","customers","suppliers","products","shipments","invoices","payments","customs_declarations"]
AR = {"ports":"الموانئ","employees":"الموظفون","customers":"العملاء","suppliers":"الموردون","products":"المنتجات","shipments":"الشحنات","invoices":"الفواتير","payments":"المدفوعات","customs_declarations":"الإقرارات الجمركية"}
NAME_COLS = {"customers":["name_ar"],"suppliers":["name_en"],"products":["name_ar","name_en"],"employees":["name_ar"],"ports":["name_ar","name_en"]}
NEAR_DUPLICATE_ALGO_VERSION = "v15-fuzzy-grade-spec-conflict"
# Spell-check only controlled/reference-like fields. Personal/company names and
# free-text descriptions are handled by duplicate/entity review, not auto-suggestion.
SPELLING_COLS = {
    "employees": ["job_title"],
    "shipments": ["origin_country", "destination_country", "status"],
    "invoices": ["status"],
    "payments": ["method", "bank_name"],
    "customs_declarations": ["customs_office"],
}

# Curated canonical vocabulary. A correction is proposed only when the value
# is exactly one edit away from one of these known-good values. Database
# frequency is never used to decide what the correct spelling should be.
CANONICAL_VALUES = {
    "job_title": ["مخلص جمركي", "مدير حسابات", "منسق لوجستيات"],
    "origin_country": ["إسبانيا", "البرازيل", "السعودية", "أوكرانيا", "الإمارات", "ألمانيا", "الصين", "تركيا", "الهند", "إيطاليا", "فرنسا", "الولايات المتحدة", "المملكة المتحدة", "اليابان", "روسيا", "مصر"],
    "destination_country": ["إسبانيا", "البرازيل", "السعودية", "أوكرانيا", "الإمارات", "ألمانيا", "الصين", "تركيا", "الهند", "إيطاليا", "فرنسا", "الولايات المتحدة", "المملكة المتحدة", "اليابان", "روسيا", "مصر"],
    "shipments.status": ["تم الإفراج", "قيد الشحن", "تم التسليم", "متأخرة"],
    "invoices.status": ["مدفوعة", "مدفوعة جزئيا", "غير مدفوعة", "متأخرة"],
    "method": ["تحويل بنكي", "خطاب اعتماد", "نقدي", "شيك"],
    "bank_name": ["البنك الأهلي المصري", "البنك التجاري الدولي", "بنك الإسكندرية", "بنك فيصل الإسلامي", "بنك التعمير والإسكان", "البنك العربي الأفريقي"],
    "customs_office": ["ميناء شرق بورسعيد", "ميناء سفاجا", "ميناء السخنة", "مطار القاهرة الدولي", "ميناء العريش", "ميناء الأدبية", "منفذ السلوم", "ميناء نويبع", "ميناء الإسكندرية"],
}

st.set_page_config(page_title="EgyptTradeAI V20 | Fast Local RAG", page_icon="📊", layout="wide")
st.markdown("""<style>
.stApp{background:#101827;color:#e7edf5}.block-container{padding-top:1.2rem}
[data-testid="stSidebar"]{background:#172438}.hero{font-size:2.2rem;font-weight:850;color:#fff}
[data-testid="stMetric"]{background:#1b2a40;border:1px solid #30435c;padding:12px;border-radius:10px}
h1,h2,h3{color:#fff}
[data-testid="stChatMessageContent"]{direction:rtl}
[data-testid="stChatMessageContent"] :is(p,li,h1,h2,h3,h4,td,th){unicode-bidi:plaintext;text-align:start}
[data-testid="stChatMessageContent"]:has(.ltr-answer){direction:ltr}
.ai-answer{direction:rtl;unicode-bidi:plaintext;text-align:start}
mark{background:#19A7A0;color:#fff;padding:0 3px;border-radius:3px}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero">EgyptTrade<span style="color:#19A7A0">AI</span></div><p>Read-only database quality, duplicate detection & audit</p>',unsafe_allow_html=True)


@st.cache_resource(show_spinner="جاري تحميل النموذج المحلي في الذاكرة (مرة واحدة فقط)...")
def get_local_generator():
    """One model instance for the whole app: loaded once, reused by every page and rerun."""
    from local_generator import LocalGenerator
    return LocalGenerator()


_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9_\-+./&()' ]*[A-Za-z0-9)]|[A-Za-z]")


def fix_bidi(text: str) -> str:
    """Wrap English runs inside Arabic lines with Unicode isolates (LRI…PDI), so terms like
    Self-Attention keep their place in the sentence instead of jumping around."""
    out = []
    for line in str(text).split("\n"):
        if re.search(r"[\u0600-\u06FF]", line) and not line.lstrip().startswith("|"):
            line = _LATIN_RUN.sub(lambda m: "\u2066" + m.group(0) + "\u2069", line)
        out.append(line)
    return "\n".join(out)


def stream_markdown(chunks, ltr: bool = False) -> str:
    """Show tokens live, re-rendering with bidi fixes; returns the full text."""
    box, text = st.empty(), ""
    marker = '<span class="ltr-answer"></span>' if ltr else ""
    for chunk in chunks:
        text += chunk
        box.markdown(marker + (text if ltr else fix_bidi(text)) + " ▌", unsafe_allow_html=True)
    box.markdown(marker + (text if ltr else fix_bidi(text)), unsafe_allow_html=True)
    return text


SUMMARY_WORDS = ("لخص", "لخّص", "ملخص", "تلخيص", "summary", "summarize", "summarise", "abstract")

def blank(v):
    if v is None: return True
    try:
        if pd.isna(v): return True
    except Exception: pass
    return isinstance(v,str) and not v.strip()

def norm(v):
    if blank(v): return ""
    s=unicodedata.normalize("NFKC",str(v)).casefold().strip()
    s=re.sub(r"[إأآٱ]","ا",s).replace("ى","ي").replace("ة","ه")
    s=re.sub(r"[ًٌٍَُِّْـ]","",s)
    s=re.sub(r"[^\w\u0600-\u06FF]+"," ",s)
    return " ".join(s.split())

def lev_ratio(a,b):
    a,b=norm(a),norm(b)
    if a==b:return 100.0
    if not a or not b:return 0.0
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return 100*(1-prev[-1]/max(len(a),len(b)))

def jaro_winkler(a,b):
    a,b=norm(a),norm(b)
    if a==b:return 100.0
    if not a or not b:return 0.0
    radius=max(len(a),len(b))//2-1
    am=[False]*len(a); bm=[False]*len(b); matches=0
    for i,ch in enumerate(a):
        lo=max(0,i-radius); hi=min(i+radius+1,len(b))
        for j in range(lo,hi):
            if not bm[j] and ch==b[j]:
                am[i]=True; bm[j]=True; matches+=1; break
    if not matches:return 0.0
    aa=[a[i] for i in range(len(a)) if am[i]]
    bb=[b[j] for j in range(len(b)) if bm[j]]
    trans=sum(x!=y for x,y in zip(aa,bb))/2
    m=matches
    jaro=(m/len(a)+m/len(b)+(m-trans)/m)/3
    prefix=0
    for x,y in zip(a,b):
        if x==y and prefix<4:prefix+=1
        else:break
    return 100*(jaro+prefix*0.1*(1-jaro))

def trigram_score(a,b):
    a,b=norm(a),norm(b)
    if a==b:return 100.0
    def grams(s):
        s="  "+s+"  "
        return {s[i:i+3] for i in range(max(0,len(s)-2))}
    x,y=grams(a),grams(b)
    return 100*(2*len(x&y)/(len(x)+len(y))) if x or y else 0.0

def similarity(a,b,method):
    if method=="Levenshtein": return lev_ratio(a,b)
    if method=="Jaro-Winkler": return jaro_winkler(a,b)
    if method=="Trigram": return trigram_score(a,b)
    return max(lev_ratio(a,b),jaro_winkler(a,b),trigram_score(a,b))

def disp(df):
    if df is None:return pd.DataFrame()
    out=df.copy()
    for c in out.columns:
        if out[c].dtype=="object":
            ts={type(x) for x in out[c] if not blank(x)}
            if len(ts)>1: out[c]=out[c].map(lambda x:x.isoformat() if hasattr(x,"isoformat") else str(x) if not blank(x) else None)
    return out

def num(s): return pd.to_numeric(s,errors="coerce")
def percent(n,d): return round(float(n)/float(d)*100,2) if d else 0.0
def add(rows,t,row,col,kind,rule,value=None,related=None,score=None,suggest=None,conf=None):
    rows.append({"table":t,"record_id":row.get("id"),"column":col,"issue_type":kind,"rule":rule,
    "value":row.get(col) if value is None else value,"related_record_id":related,
    "similarity_percentage":score,"suggested_correction":suggest,"confidence_percentage":conf})

@st.cache_data(ttl=300, show_spinner=False)
def validate(t,df,all_data):
    out=[]
    if df.empty:return pd.DataFrame()
    # Only fields that are essential by the supplied database's business role are
    # treated as mandatory. Nullable descriptive/contact fields are not errors merely
    # because they are legitimately absent.
    required_fields = {
        "ports": ["name_ar", "name_en", "port_type"],
        "employees": ["name_ar"],
        "customers": ["name_ar"],
        "suppliers": ["name_en"],
        "products": ["name_ar", "name_en", "hs_code"],
        "shipments": ["shipment_no", "shipment_type", "product_id", "quantity", "ship_date"],
        "invoices": ["invoice_no", "shipment_id", "issue_date", "amount", "total_amount"],
        "payments": ["invoice_id", "payment_date", "amount", "method"],
        "customs_declarations": ["declaration_no", "shipment_id", "hs_code"]
    }
    for c in required_fields.get(t, []):
        if c not in df.columns:
            continue
        mask=df[c].map(blank)
        for i in df.index[mask]:
            add(out,t,df.loc[i],c,"Missing","Required field is NULL or empty")
    # Original requirement: Egyptian mobile format applies to customers and employees.
    if t in ["customers","employees"] and "phone" in df:
        p=df.phone.fillna("").astype(str).str.replace(r"[\s\-()]","",regex=True).str.replace(r"\.0$","",regex=True)
        for i in df.index[df.phone.notna() & ~p.str.fullmatch(r"01[0125]\d{8}")]:
            add(out,t,df.loc[i],"phone","Format","Egyptian mobile must be 11 digits and start with 010/011/012/015")
    if t=="customers" and "tax_id" in df:
        p=df.tax_id.fillna("").astype(str).str.replace(r"\.0$","",regex=True).str.strip()
        for i in df.index[df.tax_id.notna() & ~p.str.fullmatch(r"\d{9}")]:add(out,t,df.loc[i],"tax_id","Format","Tax ID must contain exactly 9 digits")
    if "email" in df:
        p=df.email.fillna("").astype(str).str.strip()
        for i in df.index[df.email.notna() & ~p.str.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+")]:add(out,t,df.loc[i],"email","Format","Email must contain a local part, @, domain and suffix")
    if t in ["products","customs_declarations"] and "hs_code" in df:
        p=df.hs_code.fillna("").astype(str).str.replace(r"\.0$","",regex=True).str.strip()
        for i in df.index[df.hs_code.notna() & ~p.str.fullmatch(r"\d{8}")]:add(out,t,df.loc[i],"hs_code","Format","HS code must contain exactly 8 digits")
    nonneg={"shipments":["quantity","unit_price_usd","weight_kg"],"invoices":["amount","tax_amount","total_amount"],"payments":["amount"],"customs_declarations":["declared_value","duty_amount"]}
    for c in nonneg.get(t,[]):
        if c in df:
            x=num(df[c])
            for i in df.index[x.notna() & (x<0)]:add(out,t,df.loc[i],c,"Logic","Quantity, weight and monetary values cannot be negative")
    # date chronology and future date rules
    for c in df.columns:
        if c.endswith("_date") or c.endswith("_at"):
            d=pd.to_datetime(df[c],errors="coerce")
            for i in df.index[d.notna() & (d.dt.date>date.today())]:
                add(out,t,df.loc[i],c,"Logic","Historical/business date is in the future")
    if t=="shipments" and {"ship_date","arrival_date"}.issubset(df.columns):
        a,b=pd.to_datetime(df.ship_date,errors="coerce"),pd.to_datetime(df.arrival_date,errors="coerce")
        for i in df.index[a.notna()&b.notna()&(b<a)]:add(out,t,df.loc[i],"arrival_date","Logic","Arrival date must be on/after ship date")
    if t=="invoices" and {"issue_date","due_date"}.issubset(df.columns):
        a,b=pd.to_datetime(df.issue_date,errors="coerce"),pd.to_datetime(df.due_date,errors="coerce")
        for i in df.index[a.notna()&b.notna()&(b<a)]:add(out,t,df.loc[i],"due_date","Logic","Due date must be on/after issue date")
    if t=="invoices" and {"amount","tax_amount","total_amount"}.issubset(df.columns):
        a,b,c=map(num,[df.amount,df.tax_amount,df.total_amount]); m=a.notna()&b.notna()&c.notna()&((a+b-c).abs()>0.01)
        for i in df.index[m]:add(out,t,df.loc[i],"total_amount","Logic","total_amount must equal amount + tax_amount (tolerance 0.01)")
    if t=="customs_declarations" and {"shipment_id","hs_code"}.issubset(df.columns):
        sh,pr=all_data.get("shipments",pd.DataFrame()),all_data.get("products",pd.DataFrame())
        if {"id","product_id"}.issubset(sh.columns) and {"id","hs_code"}.issubset(pr.columns):
            lk=sh.merge(pr[["id","hs_code"]].rename(columns={"id":"product_id","hs_code":"expected_hs_code"}),on="product_id",how="left").set_index("id").expected_hs_code
            exp=df.shipment_id.map(lk); actual=df.hs_code.fillna("").astype(str).str.replace(r"\.0$","",regex=True).str.strip()
            expected=exp.fillna("").astype(str).str.replace(r"\.0$","",regex=True).str.strip()
            for i in df.index[exp.notna()&df.hs_code.notna()&actual.ne(expected)]:
                add(out,t,df.loc[i],"hs_code","Cross-table mismatch",
                    "Declaration HS code must match the HS code of the shipment product",
                    related=df.loc[i,"shipment_id"])
    cols=[c for c in df.columns if c.lower()!="id"]
    if cols:
        m=df.duplicated(subset=cols,keep=False)
        duplicate_rows=df.loc[m]
        for i in duplicate_rows.index:
            peers=duplicate_rows[duplicate_rows[cols].astype(str).eq(df.loc[i,cols].astype(str)).all(axis=1)]
            peer_ids=[str(x) for x in peers["id"].tolist() if x!=df.loc[i,"id"]]
            add(out,t,df.loc[i],"(all columns except id)","Duplicate",
                "Exact duplicate across every column except id",
                related=", ".join(peer_ids) if peer_ids else None)
    keys={"shipments":["shipment_no"],"invoices":["invoice_no"],"customs_declarations":["declaration_no"]}
    for c in keys.get(t,[]):
        if c in df:
            m=df[c].notna()&df[c].duplicated(keep=False)
            for i in df.index[m]:
                peers=df.index[m & df[c].eq(df.loc[i,c])].tolist()
                peer_ids=[str(df.loc[j,"id"]) for j in peers if j!=i] if "id" in df.columns else []
                add(out,t,df.loc[i],c,"Repeated business key",
                    f"{c} is reused by multiple records; review the related record before classifying it as a duplicate",
                    related=", ".join(peer_ids) if peer_ids else None)
    return pd.DataFrame(out)

@st.cache_data(ttl=300, show_spinner=False)
def exact_groups(df):
    cols=[c for c in df.columns if c.lower()!="id"]
    if not cols:return pd.DataFrame()
    x=df[df.duplicated(cols,keep=False)].copy()
    if x.empty:return x
    x["duplicate_group"]=x[cols].astype(str).agg("¦".join,axis=1).factorize()[0]+1
    return x.sort_values("duplicate_group")

def _identity_evidence(table, row_a, row_b):
    """Return strong identity keys and weak contextual matches.

    HS codes classify product families; they are not unique product identifiers.
    """
    strong_fields = {
        "customers": ["tax_id", "commercial_reg", "phone", "email"],
        "suppliers": ["vat_no", "phone", "email"],
        "employees": ["phone", "email"],
    }.get(table, [])
    weak_fields = {
        "customers": ["city", "governorate"],
        "suppliers": ["country", "city"],
        "products": ["category", "unit", "hs_code"],
        "employees": ["department", "job_title"],
    }.get(table, [])
    strong, weak = [], []
    for col in strong_fields:
        if col in row_a.index and col in row_b.index:
            a, b = norm(row_a[col]), norm(row_b[col])
            if a and b and a == b:
                strong.append(col)
    for col in weak_fields:
        if col in row_a.index and col in row_b.index:
            a, b = norm(row_a[col]), norm(row_b[col])
            if a and b and a == b:
                weak.append(col)
    return strong, weak


def _product_spec_signature(value):
    """Extract material product specifications, tolerating one typo in 'grade'."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = text.replace("كيلوجرام", "كجم").replace("كيلو جرام", "كجم")
    specs = {}
    weights = []
    for number, unit in re.findall(r"(\d+(?:[.,]\d+)?)\s*(kg|كجم|g|جم|طن)", text, flags=re.I):
        amount = float(number.replace(",", "."))
        u = unit.casefold()
        canonical_unit = "kg" if u in ("kg", "كجم") else "g" if u in ("g", "جم") else "ton"
        weights.append((canonical_unit, amount))
    if weights:
        specs["pack_weight"] = set(weights)

    # Detect Grade / Gradde / Grdae (one edit away) and retain the qualifier.
    tokens = re.findall(r"[a-z0-9]+", text)
    grade_values = set()
    grade_present = False
    for i, token in enumerate(tokens):
        if token == "grade" or _edit_distance_one(token, "grade"):
            grade_present = True
            if i + 1 < len(tokens) and re.fullmatch(r"[a-z0-9]+", tokens[i + 1]):
                grade_values.add(tokens[i + 1].casefold())
    # Arabic grade labels.
    arabic_grades = re.findall(r"درجة\s*(اولى|أولى|ثانيه|ثانية|ثالثه|ثالثة|[a-z0-9]+)", text, flags=re.I)
    if arabic_grades:
        grade_present = True
        grade_values.update(v.casefold() for v in arabic_grades)
    if grade_present:
        specs["grade"] = grade_values or {"unspecified"}
    return specs


def _product_spec_conflicts(row_a, row_b):
    """Reject pairs with conflicting or one-sided pack/grade specifications."""
    def collect(row):
        combined = {}
        for col in ("name_ar", "name_en"):
            if col in row.index and not blank(row[col]):
                for key, values in _product_spec_signature(row[col]).items():
                    combined.setdefault(key, set()).update(values)
        return combined

    specs_a, specs_b = collect(row_a), collect(row_b)
    conflicts = []
    for key in set(specs_a) | set(specs_b):
        # If only one record states a material specification, do not call it a
        # strong duplicate: the missing value could hide a genuine variant.
        if key not in specs_a or key not in specs_b:
            conflicts.append(key + " (missing on one record)")
        elif specs_a[key].isdisjoint(specs_b[key]):
            conflicts.append(key)
    return conflicts

def _product_context_match(row_a,row_b):
    """Products need matching category AND unit; HS code is supporting only."""
    required = ["category", "unit"]
    if not all(c in row_a.index and c in row_b.index for c in required):
        return False, []
    matches = []
    for col in required:
        a, b = norm(row_a[col]), norm(row_b[col])
        if not a or not b or a != b:
            return False, matches
        matches.append(col)
    if "hs_code" in row_a.index and "hs_code" in row_b.index:
        a, b = norm(row_a["hs_code"]), norm(row_b["hs_code"])
        if a and b and a == b:
            matches.append("hs_code (supporting only)")
    return True, matches


def _same_non_id_record(row_a, row_b):
    """True when all shared non-ID columns are equal after null-safe comparison."""
    cols = [c for c in row_a.index if c != "id" and c in row_b.index]
    if not cols:
        return False
    for c in cols:
        a, b = row_a[c], row_b[c]
        if blank(a) and blank(b):
            continue
        if blank(a) != blank(b):
            return False
        try:
            if pd.isna(a) and pd.isna(b):
                continue
        except Exception:
            pass
        if str(a).strip() != str(b).strip():
            return False
    return True


@st.cache_data(ttl=300, show_spinner=False)
def near_pairs(t,df,threshold,method,algorithm_version=NEAR_DUPLICATE_ALGO_VERSION):
    """Conservative near-duplicate candidates with identity corroboration.

    Name similarity alone is never labelled as a duplicate. Strong identifiers
    (tax/registration IDs, phone, email, VAT or HS code) raise a pair's priority.
    Exact full-row duplicates are left to the Exact Duplicates report.
    """
    rows=[]
    # The project requirement asks for entity resolution on these four entities.
    if t not in {"customers", "suppliers", "products", "employees"}:
        return pd.DataFrame()
    for col in NAME_COLS.get(t,[]):
        if col not in df or "id" not in df: continue
        vals=df[df[col].notna() & df[col].astype(str).str.strip().ne("")].reset_index(drop=True)
        names=[norm(v) for v in vals[col].astype(str)]
        n=len(vals)
        if n<2: continue
        pairs=set()
        selected_methods=[method] if method!="Maximum of the three" else ["Levenshtein","Jaro-Winkler","Trigram"]
        # Exact normalized names remain candidates, but are not enough by themselves.
        same={}
        for i,name in enumerate(names):
            if name: same.setdefault(name,[]).append(i)
        for ids in same.values():
            if len(ids)>1:
                pairs.update((ids[a],ids[b]) for a in range(len(ids)) for b in range(a+1,len(ids)))
        if RAPIDFUZZ_AVAILABLE and any(m in selected_methods for m in ["Levenshtein","Jaro-Winkler"]):
            choices={i:names[i] for i in range(n)}
            for m in selected_methods:
                scorer = RFLevenshtein.normalized_similarity if m=="Levenshtein" else RFJaroWinkler.normalized_similarity if m=="Jaro-Winkler" else None
                if scorer is None: continue
                # Candidate retrieval threshold is deliberately broad; final
                # acceptance below also requires identity evidence or a stricter name threshold.
                matches_cutoff=max(0.75, threshold/100.0)
                for i,q in enumerate(names):
                    matches=rf_process.extract(q,choices,scorer=scorer,score_cutoff=matches_cutoff,limit=None)
                    for _,score,j in matches:
                        if i<j: pairs.add((i,j))
        # Exhaustive search for small/medium tables prevents missing short-name variants.
        if n<=2000 and (not RAPIDFUZZ_AVAILABLE or "Trigram" in selected_methods):
            pairs.update((i,j) for i in range(n) for j in range(i+1,n))
        # Trigram blocking for larger tables.
        if n>2000 and ("Trigram" in selected_methods or not RAPIDFUZZ_AVAILABLE or any(m in selected_methods for m in ["Levenshtein","Jaro-Winkler"])):
            postings={}
            for i,name in enumerate(names):
                padded="  "+name+"  "
                grams={padded[k:k+3] for k in range(max(0,len(padded)-2))}
                for g in grams: postings.setdefault(g,[]).append(i)
            for ids in postings.values():
                for a in range(len(ids)):
                    i=ids[a]
                    for j in ids[a+1:]:
                        if abs(len(names[i])-len(names[j])) <= max(2, int((1-threshold/100.0)*max(len(names[i]),len(names[j])))):
                            pairs.add((min(i,j),max(i,j)))
        # Stricter name-only thresholds reduce common-prefix false positives.
        name_only_min = {"customers":94.0, "suppliers":94.0, "employees":95.0, "products":93.0}.get(t,94.0)
        for i,j in pairs:
            row_a, row_b = vals.iloc[i], vals.iloc[j]
            a,b=row_a[col],row_b[col]
            score=similarity(a,b,method)
            if score < threshold or _same_non_id_record(row_a,row_b):
                continue
            strong, weak = _identity_evidence(t,row_a,row_b)
            if t == "products":
                spec_conflicts = _product_spec_conflicts(row_a, row_b)
                if spec_conflicts:
                    # Different pack sizes / grades / trade qualifiers are distinct variants.
                    continue
                product_context_ok, product_context_fields = _product_context_match(row_a,row_b)
                if product_context_ok and score >= max(96.0, threshold):
                    candidate_type="Product candidate – matching name/specifications and category/unit"
                    priority="High review"
                    action="Manually verify product identity and full specifications; never auto-merge"
                    weak = product_context_fields
                elif score >= 97.0:
                    candidate_type="Product name similarity only – unconfirmed"
                    priority="Manual review"
                    action="Do not merge; verify category, unit, HS Code and all specifications"
                else:
                    continue
            elif strong and score >= max(80.0, threshold-5):
                candidate_type="Strong candidate – matching identifier"
                priority="High"
                action="Review matching identifier and confirm entity identity"
            elif score >= name_only_min:
                candidate_type="Name similarity only – unconfirmed"
                priority="Manual review"
                action="Do not merge without independent identity evidence"
            else:
                continue
            rows.append({
                "table":t,"name_column":col,
                "record_id_1":row_a["id"],"name_1":a,
                "record_id_2":row_b["id"],"name_2":b,
                "similarity_percentage":round(score,2),
                "threshold_percentage":threshold,"method":method,
                "candidate_type":candidate_type,
                "matching_identifiers":", ".join(strong) if strong else "",
                "matching_context_fields":", ".join(weak) if weak else "",
                "review_priority":priority,"recommended_action":action,
                "candidate_search":"RapidFuzz/trigram candidate retrieval; conservative entity evidence filter"
            })
    result=pd.DataFrame(rows)
    if not result.empty:
        # Collapse Arabic/English comparisons into one record pair.
        result["compared_name_columns"] = result["name_column"]
        result = result.sort_values(["table", "record_id_1", "record_id_2", "similarity_percentage"], ascending=[True, True, True, False])
        result = result.groupby(["table", "record_id_1", "record_id_2"], as_index=False, sort=False).agg({
            "name_column": "first", "name_1": "first", "name_2": "first",
            "similarity_percentage": "max", "threshold_percentage": "first", "method": "first",
            "candidate_type": "first", "matching_identifiers": "first", "matching_context_fields": "first",
            "review_priority": "first", "recommended_action": "first", "candidate_search": "first",
            "compared_name_columns": lambda x: ", ".join(sorted(set(map(str, x))))
        })
        result=result.sort_values(["review_priority","similarity_percentage"],ascending=[True,False])
    return result

def _edit_distance_one(a, b):
    """Return True only for identical tokens or a single-character edit."""
    if a == b:
        return False
    if abs(len(a) - len(b)) > 1:
        return False
    # Two-pointer Levenshtein check with a maximum distance of one.
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1; j += 1
        else:
            edits += 1
            if edits > 1:
                return False
            if len(a) > len(b): i += 1
            elif len(b) > len(a): j += 1
            else: i += 1; j += 1
    if i < len(a) or j < len(b):
        edits += 1
    return edits == 1


def _safe_spelling_candidate(current, candidate):
    """Accept only a one-edit typo in a controlled field; preserve digits and tokens."""
    a, b = norm(current), norm(candidate)
    if not a or not b or a == b:
        return False
    # Codes, shipment/invoice references, weights, dates and all numeric tokens
    # must remain identical. In practice identifiers are not spelling fields.
    if re.findall(r"\d+", str(current)) != re.findall(r"\d+", str(candidate)):
        return False
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb):
        return False
    changed = [i for i, (x, y) in enumerate(zip(ta, tb)) if x != y]
    return len(changed) == 1 and _edit_distance_one(ta[changed[0]], tb[changed[0]])


@st.cache_data(ttl=300, show_spinner=False)
def spelling(data):
    """Suggest only one-edit corrections against curated canonical values."""
    rows = []
    for table, columns in SPELLING_COLS.items():
        df = data.get(table, pd.DataFrame())
        for col in columns:
            if col not in df.columns:
                continue
            # Status vocabularies differ between shipments and invoices.
            vocab_key = f"{table}.{col}" if f"{table}.{col}" in CANONICAL_VALUES else col
            canonical = CANONICAL_VALUES.get(vocab_key, [])
            for idx, row in df.iterrows():
                current = row.get(col)
                if blank(current):
                    continue
                current_s = str(current).strip()
                current_norm = norm(current_s)
                if not current_norm:
                    continue
                # Normalization-only differences (e.g. أ/ا) are not spelling errors.
                candidates = []
                for target in canonical:
                    target_norm = norm(target)
                    if current_norm == target_norm:
                        continue
                    if _safe_spelling_candidate(current_s, target):
                        score = similarity(current_s, target, "Levenshtein")
                        candidates.append((score, target))
                # Do not guess when more than one canonical value is equally plausible.
                if candidates:
                    best_score = max(score for score, _ in candidates)
                    best = sorted({target for score, target in candidates if score == best_score})
                    if len(best) == 1 and best_score >= 85:
                        rows.append({
                            "table": table, "record_id": row.get("id"), "column": col,
                            "current_value": current, "suggested_correction": best[0],
                            "confidence_percentage": round(best_score, 2),
                            "reason": "Matched a curated canonical value with one-character edit; manual confirmation required"
                        })
                    elif len(best) > 1:
                        rows.append({
                            "table": table, "record_id": row.get("id"), "column": col,
                            "current_value": current, "suggested_correction": "",
                            "confidence_percentage": round(best_score, 2),
                            "reason": "Ambiguous match to multiple canonical values; manual review required"
                        })
    return pd.DataFrame(rows, columns=["table", "record_id", "column", "current_value", "suggested_correction", "confidence_percentage", "reason"])

# Canonical bank names are used for analytics only; source database values are never modified.
BANK_ALIASES = {
    "بنك القاهرة": ["بنك القاهرة"],
    "بنك الإسكندرية": ["بنك الإسكندرية", "بنك الاسكندرية", "بنك الإسكندري", "بنك الإسكندريه", "بنك لاإسكندرية", "ننـك الإسكندرية", "ننک الإسكندرية", "ننـك الاسكندرية", "ننـك الإسكندرية"],
    "بنك فيصل الإسلامي": ["بنك فيصل الإسلامي", "بنك فيصل الاسلاي", "بنك فيصل الإلسامي", "بنك فيصل الاسلامي"],
    "البنك العربي الأفريقي": ["البنك العربي الأفريقي", "البنك اعربي الأفريقي"],
    "بنك التعمير والإسكان": ["بنك التعمير والإسكان", "بن التعمير والإسكان", "بنك التعمير والسإكان"],
    "البنك الأهلي المصري": ["البنك الأهلي المصري", "البنك الاهلي المصري", "البنك الأهلي المصير", "البنك الأهلى المصري", "الننك الأهلي المصري"],
    "بنك مصر": ["بنك مصر"],
    "البنك التجاري الدولي": ["البنك التجاري الدولي", "البنك التجاري الدوليي", "البنك التجاري الدولى", "البنك التجارى الدولي", "البنك التجاري ادولي", "البنك التجارري الدولي"],
}
_BANK_LOOKUP = {norm(alias): canonical for canonical, aliases in BANK_ALIASES.items() for alias in aliases}

def canonical_bank_name(value):
    if blank(value):
        return "غير محدد"
    key = norm(value)
    if key in _BANK_LOOKUP:
        return _BANK_LOOKUP[key]
    # Conservative fallback: only a unique one-edit match against canonical labels.
    candidates = [name for name in BANK_ALIASES if _edit_distance_one(key, norm(name))]
    return candidates[0] if len(candidates) == 1 else str(value).strip()


@st.cache_data(ttl=300, show_spinner=False)
def trade_analytics(data):
    out={}; sh=data.get("shipments",pd.DataFrame()).copy()
    if not sh.empty:
        for c in ["quantity","unit_price_usd","weight_kg"]:
            if c in sh:sh[c]=num(sh[c])
        sh["shipment_value_usd"]=sh.get("quantity",0)*sh.get("unit_price_usd",0)
        typ=sh.get("shipment_type",pd.Series("Unknown",index=sh.index)).fillna("Unknown")
        out["by_type"]=sh.assign(shipment_type=typ).groupby("shipment_type",dropna=False).agg(shipment_count=("id","count"),total_weight_kg=("weight_kg","sum"),total_value_usd=("shipment_value_usd","sum")).reset_index()
        if "ship_date" in sh:
            dt=pd.to_datetime(sh.ship_date,errors="coerce")
            sh["month"]=dt.dt.to_period("M").astype(str); sh["year"]=dt.dt.year
            for key,group_cols in [("monthly",["month","shipment_type"]),("yearly",["year","shipment_type"])]:
                out[key]=sh.groupby(group_cols,dropna=False).agg(shipment_count=("id","count"),total_weight_kg=("weight_kg","sum"),total_value_usd=("shipment_value_usd","sum")).reset_index()
        if "customer_id" in sh:
            agg=sh.groupby("customer_id",dropna=False).agg(shipment_count=("id","count"),shipment_value_usd=("shipment_value_usd","sum")).reset_index()
            cu=data.get("customers",pd.DataFrame())
            if not cu.empty and "id" in cu:
                cols=["id"]+[c for c in ["name_ar","tax_id","commercial_reg"] if c in cu]
                agg=agg.merge(cu[cols].rename(columns={"id":"customer_id"}),on="customer_id",how="left")
            if "name_ar" in agg:
                agg["normalized_customer"]=agg.name_ar.map(norm)
                # Merge only using strong identifiers (tax/commercial registration),
                # falling back to normalized exact names. Fuzzy-only matches remain
                # review candidates and are never silently consolidated.
                tax=agg.get("tax_id",pd.Series("",index=agg.index)).fillna("").astype(str).str.strip()
                cr=agg.get("commercial_reg",pd.Series("",index=agg.index)).fillna("").astype(str).str.strip()
                agg["customer_merge_key"]=[("TAX:"+x if x and x.lower()!="nan" else "CR:"+y if y and y.lower()!="nan" else "NAME:"+z if z else "ID:"+str(cid)) for x,y,z,cid in zip(tax,cr,agg.normalized_customer,agg.customer_id)]
                agg=agg.groupby("customer_merge_key",dropna=False).agg(customer_name=("name_ar","first"),customer_ids=("customer_id",lambda x:", ".join(map(str,x))),shipment_count=("shipment_count","sum"),shipment_value_usd=("shipment_value_usd","sum")).reset_index()
            out["top_customers_by_count"]=agg.sort_values(["shipment_count","shipment_value_usd"],ascending=False).head(10)
            out["top_customers_by_value"]=agg.sort_values(["shipment_value_usd","shipment_count"],ascending=False).head(10)
            out["top_customers"]=out["top_customers_by_count"]
        if "supplier_id" in sh:
            agg=sh.dropna(subset=["supplier_id"]).groupby("supplier_id").agg(shipment_count=("id","count"),shipment_value_usd=("shipment_value_usd","sum")).reset_index()
            su=data.get("suppliers",pd.DataFrame())
            if not su.empty:agg=agg.merge(su[[c for c in ["id","name_en","country"] if c in su]].rename(columns={"id":"supplier_id"}),on="supplier_id",how="left")
            out["top_suppliers"]=agg.sort_values("shipment_count",ascending=False).head(10)
        if "origin_country" in sh:
            isimp=sh.get("shipment_type",pd.Series("",index=sh.index)).astype(str).str.casefold().isin(["import","imports","استيراد"])
            out["origin_country"]=sh[isimp].groupby("origin_country",dropna=False).size().reset_index(name="shipment_count").sort_values("shipment_count",ascending=False)
        if "product_id" in sh:
            agg=sh.groupby("product_id").agg(shipment_count=("id","count"),quantity=("quantity","sum"),shipment_value_usd=("shipment_value_usd","sum")).reset_index()
            pr=data.get("products",pd.DataFrame())
            if not pr.empty:agg=agg.merge(pr[[c for c in ["id","name_ar","name_en","category"] if c in pr]].rename(columns={"id":"product_id"}),on="product_id",how="left")
            out["top_products"]=agg.sort_values("shipment_count",ascending=False).head(10)
            if "category" in agg:out["category"]=agg.groupby("category",dropna=False).agg(shipment_count=("shipment_count","sum"),shipment_value_usd=("shipment_value_usd","sum")).reset_index().sort_values("shipment_count",ascending=False)
    pay=data.get("payments",pd.DataFrame()).copy()
    if not pay.empty:
        if "amount" in pay:pay["amount"]=num(pay.amount)
        for c in ["method","bank_name"]:
            if c in pay:
                work=pay.copy()
                if c=="bank_name":
                    work["_canonical_value"]=work[c].map(canonical_bank_name)
                    g=work.groupby("_canonical_value",dropna=False).agg(
                        payment_count=("id","count"), total_amount=("amount","sum"),
                        original_name_variants=(c,lambda x:" | ".join(sorted({str(v).strip() for v in x if not blank(v)})))
                    ).reset_index().rename(columns={"_canonical_value":"bank_name"})
                    g["normalization_status"]=g.apply(
                        lambda r:"Canonicalized from variants" if r["original_name_variants"] and any(
                            str(v).strip()!=r["bank_name"] for v in r["original_name_variants"].split(" | ")
                        ) else "Canonical / unchanged",axis=1)
                else:
                    g=work.groupby(c,dropna=False).agg(payment_count=("id","count"),total_amount=("amount","sum")).reset_index()
                g["count_percentage"]=g.payment_count/g.payment_count.sum()*100 if g.payment_count.sum() else 0
                g["amount_percentage"]=g.total_amount/g.total_amount.sum()*100 if g.total_amount.sum() else 0
                out["payments_"+c]=g.sort_values("payment_count",ascending=False)
    return out


def analytics_reconciliation(data, analytics=None):
    """Reconcile analytical exports against source-table totals without modifying data."""
    analytics = analytics or trade_analytics(data)
    rows = []
    sh = data.get("shipments", pd.DataFrame()).copy()
    if not sh.empty:
        expected_count = len(sh)
        expected_value = float((num(sh.get("quantity", pd.Series(0, index=sh.index))).fillna(0) *
                                num(sh.get("unit_price_usd", pd.Series(0, index=sh.index))).fillna(0)).sum())
        expected_weight = float(num(sh.get("weight_kg", pd.Series(0, index=sh.index))).fillna(0).sum())
        for key, label in [("by_type", "Shipment totals by type"),
                           ("monthly", "Shipment totals by month"),
                           ("yearly", "Shipment totals by year"),
                           ("category", "Shipment totals by product category")]:
            frame = analytics.get(key, pd.DataFrame())
            if frame.empty:
                rows.append({"check": label, "source_value": expected_count,
                             "report_value": 0, "status": "NOT AVAILABLE"})
                continue
            report_count = int(frame["shipment_count"].sum()) if "shipment_count" in frame else 0
            # Monthly/yearly/category groupings should retain all shipment rows
            # when their grouping keys are available.
            if key in {"by_type", "monthly", "yearly", "category"}:
                ok = report_count == expected_count
                rows.append({"check": label, "source_value": expected_count,
                             "report_value": report_count, "status": "PASS" if ok else "CHECK"})
        for key, label in [("by_type", "Shipment value by type"),
                           ("by_type", "Shipment weight by type")]:
            frame = analytics.get(key, pd.DataFrame())
            col = "total_value_usd" if "value" in label.lower() else "total_weight_kg"
            report_value = float(num(frame[col]).fillna(0).sum()) if not frame.empty and col in frame else 0.0
            expected = expected_value if col == "total_value_usd" else expected_weight
            ok = abs(report_value - expected) <= max(0.01, abs(expected) * 1e-9)
            rows.append({"check": label, "source_value": round(expected, 2),
                         "report_value": round(report_value, 2), "status": "PASS" if ok else "CHECK"})
        if "origin_country" in analytics:
            imports = sh.get("shipment_type", pd.Series("", index=sh.index)).astype(str).str.casefold().isin(
                ["import", "imports", "استيراد"])
            expected_imports = int(imports.sum())
            report_imports = int(analytics["origin_country"]["shipment_count"].sum()) if not analytics["origin_country"].empty else 0
            rows.append({"check": "Imported shipments by origin country", "source_value": expected_imports,
                         "report_value": report_imports,
                         "status": "PASS" if expected_imports == report_imports else "CHECK"})
    pay = data.get("payments", pd.DataFrame()).copy()
    if not pay.empty:
        source_count = len(pay)
        source_amount = float(num(pay.get("amount", pd.Series(0, index=pay.index))).fillna(0).sum())
        for key, label in [("payments_method", "Payments grouped by method"),
                           ("payments_bank_name", "Payments grouped by bank")]:
            frame = analytics.get(key, pd.DataFrame())
            report_count = int(frame["payment_count"].sum()) if not frame.empty else 0
            report_amount = float(num(frame["total_amount"]).fillna(0).sum()) if not frame.empty and "total_amount" in frame else 0.0
            count_ok = report_count == source_count
            amount_ok = abs(report_amount - source_amount) <= max(0.01, abs(source_amount) * 1e-9)
            rows.append({"check": label + " — count", "source_value": source_count,
                         "report_value": report_count, "status": "PASS" if count_ok else "CHECK"})
            rows.append({"check": label + " — amount", "source_value": round(source_amount, 2),
                         "report_value": round(report_amount, 2), "status": "PASS" if amount_ok else "CHECK"})
    return pd.DataFrame(rows)

def to_excel(sheets):
    b=io.BytesIO()
    with pd.ExcelWriter(b,engine="openpyxl") as w:
        for name,df in sheets.items():
            if df is None:df=pd.DataFrame()
            df.to_excel(w,index=False,sheet_name=str(name)[:31])
    return b.getvalue()

@st.cache_data(ttl=120,show_spinner="Loading database tables (read-only)...")
def load_all():
    ts=get_tables()
    return ts,{t:load_table(t) for t in ts}

pages=["Dashboard","Live Table Explorer","Data Quality & Rules","Duplicate Detection","Spelling & Cleaning","Trade Analytics","AI Anomaly Detection","PDF Knowledge Base","Audit & Downloads","AI Assistant"]
page=st.sidebar.radio("القائمة الرئيسية",pages)
st.sidebar.caption("Database: egypt_trade_db | SELECT-only / Read-only")
if not RAPIDFUZZ_AVAILABLE:
    st.sidebar.warning("لتسريع بحث Levenshtein/Jaro-Winkler ثبتي rapidfuzz: pip install rapidfuzz")
if st.sidebar.button("تحديث البيانات"):
    load_all.clear()
    for cached_fn in (validate, exact_groups, near_pairs, spelling, trade_analytics):
        cached_fn.clear()
    for key in ["egypttrade_analysis_bundle","egypttrade_near_cache","egypttrade_trade_analytics"]:
        st.session_state.pop(key, None)
    st.rerun()
if DB_IMPORT_ERROR:
    st.error("تعذر استيراد database.py أو config.py");st.exception(DB_IMPORT_ERROR);st.stop()
try:
    tables,data=load_all()
except Exception as exc:
    st.error("تعذر الاتصال بقاعدة البيانات. تأكدي من تشغيل MySQL وإعدادات config.py.");st.exception(exc);st.stop()
missing_tables=sorted(set(EXPECTED_TABLES)-set(tables))
if missing_tables:st.warning("جداول غير موجودة في قاعدة البيانات: "+", ".join(missing_tables))
# Expensive quality analysis is computed once per Streamlit session, not on every page rerun.
if "egypttrade_analysis_bundle" not in st.session_state:
    with st.spinner("جاري تحليل البيانات لأول مرة... قد يستغرق ذلك بعض الوقت"):
        findings=[];summary_rows=[]
        spell_df=spelling(data)
        for t in tables:
            f=validate(t,data[t],data)
            if not spell_df.empty:
                sf=spell_df[spell_df.table==t]
                if not sf.empty:
                    f=pd.concat([f,pd.DataFrame({"table":sf.table,"record_id":sf.record_id,"column":sf.column,"issue_type":"Spelling","rule":sf.reason,"value":sf.current_value,"related_record_id":None,"similarity_percentage":sf.confidence_percentage,"suggested_correction":sf.suggested_correction,"confidence_percentage":sf.confidence_percentage})],ignore_index=True)
            if not f.empty:findings.append(f)
            affected=f.record_id.nunique() if not f.empty else 0
            total=len(data[t])
            summary_rows.append({"table":t,"table_ar":AR.get(t,t),"total_records":total,"records_with_errors":affected,
            "error_percentage":percent(affected,total),"error_instances":len(f),"quality_score":round(100-percent(affected,total),2)})
        summary=pd.DataFrame(summary_rows)
        all_findings=pd.concat(findings,ignore_index=True) if findings else pd.DataFrame(columns=["table","record_id","column","issue_type","rule","value","related_record_id","similarity_percentage","suggested_correction","confidence_percentage"])
        all_records=int(summary.total_records.sum()) if not summary.empty else 0
        affected_total=int(all_findings[["table","record_id"]].drop_duplicates().shape[0]) if not all_findings.empty else 0
        exact_by={t:exact_groups(data[t]) for t in tables}
        exact_all=pd.concat([x.assign(table=t) for t,x in exact_by.items() if not x.empty],ignore_index=True) if any(not x.empty for x in exact_by.values()) else pd.DataFrame()
        dup_records=len(exact_all)
        top_columns=all_findings.groupby(["table","column"]).size().reset_index(name="error_instances").sort_values("error_instances",ascending=False).head(10) if not all_findings.empty else pd.DataFrame()
        worst=summary.sort_values("quality_score").head(1) if not summary.empty else pd.DataFrame()
        st.session_state["egypttrade_analysis_bundle"]={
            "spell_df":spell_df,"summary":summary,"all_findings":all_findings,
            "all_records":all_records,"affected_total":affected_total,"exact_by":exact_by,
            "exact_all":exact_all,"dup_records":dup_records,"top_columns":top_columns,"worst":worst
        }
bundle=st.session_state["egypttrade_analysis_bundle"]
spell_df=bundle["spell_df"]; summary=bundle["summary"]; all_findings=bundle["all_findings"]
all_records=bundle["all_records"]; affected_total=bundle["affected_total"]
exact_by=bundle["exact_by"]; exact_all=bundle["exact_all"]; dup_records=bundle["dup_records"]
top_columns=bundle["top_columns"]; worst=bundle["worst"]

if page=="Dashboard":
    st.header("لوحة المتابعة الشاملة")
    c=st.columns(4);c[0].metric("إجمالي السجلات",f"{all_records:,}");c[1].metric("سجلات بها خطأ واحد على الأقل",f"{affected_total:,}");c[2].metric("نسبة السجلات المتأثرة",f"{percent(affected_total,all_records):.2f}%");c[3].metric("نسبة السجلات ضمن مجموعات تكرار حرفي",f"{percent(dup_records,all_records):.2f}%")
    c=st.columns(3);c[0].metric("السجلات داخل مجموعات تكرار حرفي",f"{dup_records:,}");c[1].metric("إجمالي مشكلات الفحص",f"{len(all_findings):,}");c[2].metric("الجداول المحملة",len(tables))
    st.subheader("نسبة السجلات المتأثرة بكل جدول")
    if not summary.empty:st.plotly_chart(px.bar(summary,x="table_ar",y="error_percentage",text="error_percentage",labels={"table_ar":"الجدول","error_percentage":"السجلات المتأثرة %"}),width="stretch")
    if not worst.empty:st.warning(f"أسوأ جدول حسب درجة الجودة: {worst.iloc[0].table} — الجودة {worst.iloc[0].quality_score:.2f}/100")
    st.subheader("توزيع أنواع الأخطاء")
    if not all_findings.empty:st.plotly_chart(px.pie(all_findings.groupby("issue_type").size().reset_index(name="count"),names="issue_type",values="count",hole=.4),width="stretch")
    st.subheader("أكثر 10 أعمدة بها أخطاء");st.dataframe(disp(top_columns),width="stretch",hide_index=True)
    st.subheader("جودة كل جدول");st.dataframe(disp(summary),width="stretch",hide_index=True)

elif page=="Live Table Explorer":
    st.header("مستكشف الجداول المباشر")
    t=st.selectbox("اختاري الجدول",tables);df=data[t]
    st.write(f"عدد السجلات: {len(df):,} | عدد الأعمدة: {len(df.columns)}")
    st.dataframe(disp(df.head(2000)),width="stretch")
    st.download_button("تحميل CSV",df.to_csv(index=False).encode("utf-8-sig"),f"{t}.csv","text/csv")
    st.download_button("تحميل Excel",to_excel({t:df}),f"{t}.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

elif page=="Data Quality & Rules":
    st.header("جودة البيانات وقواعد الفحص")
    st.markdown("**معادلة نسبة السجلات المتأثرة:** عدد السجلات التي تحتوي على مشكلة واحدة على الأقل ÷ إجمالي سجلات الجدول × 100. **درجة الجودة:** 100 − نسبة السجلات المتأثرة. يُحسب السجل مرة واحدة في النسبة حتى لو احتوى على عدة مشكلات.")
    affected_here = int(all_findings[["table","record_id"]].drop_duplicates().shape[0]) if not all_findings.empty else 0
    m1,m2,m3=st.columns(3)
    m1.metric("إجمالي المشكلات المكتشفة",f"{len(all_findings):,}")
    m2.metric("السجلات المتأثرة الفريدة",f"{affected_here:,}")
    m3.metric("إجمالي السجلات",f"{all_records:,}")
    st.caption("عدد المشكلات قد يكون أكبر من عدد السجلات المتأثرة؛ لأن السجل الواحد قد يحتوي على أكثر من مشكلة.")
    st.dataframe(disp(summary),width="stretch",hide_index=True)
    if not all_findings.empty:
        st.subheader("أنواع الأخطاء لكل جدول")
        cross=pd.crosstab(all_findings.table,all_findings.issue_type).reset_index()
        st.dataframe(disp(cross),width="stretch",hide_index=True)
        st.caption("تفسير مهم: Duplicate يعني تطابق جميع الأعمدة باستثناء id. أما Repeated business key فيعني تكرار رقم الشحنة أو الفاتورة أو الإقرار فقط؛ لا يُعد ذلك إثباتًا أن السجلين مكرران، ويجب مراجعة السجل المرتبط.")
        type_summary=all_findings.groupby("issue_type").size().reset_index(name="error_instances")
        type_summary["percentage_of_all_errors"]=type_summary.error_instances/len(all_findings)*100
        st.subheader("نسبة كل نوع من إجمالي المشكلات")
        st.dataframe(disp(type_summary),width="stretch",hide_index=True)
        st.plotly_chart(px.bar(all_findings.groupby(["table","issue_type"]).size().reset_index(name="count"),x="table",y="count",color="issue_type",barmode="group"),width="stretch")
        t=st.selectbox("اختاري الجدول",["All"]+tables)
        f=all_findings if t=="All" else all_findings[all_findings.table==t]
        st.subheader(f"نتائج الفحص — {len(f):,} مشكلة")
        st.dataframe(disp(f),width="stretch",hide_index=True)
        examples=(f.drop_duplicates(["table","record_id"]).groupby("table",group_keys=False).head(10))
        st.caption(f"أمثلة: حتى 10 سجلات لكل جدول عند توافرها ({len(examples)} إجمالًا)")
        st.dataframe(disp(examples),width="stretch",hide_index=True)
        st.download_button("تحميل تقرير الأخطاء CSV",f.to_csv(index=False).encode("utf-8-sig"),"data_quality_findings.csv","text/csv")
        st.download_button("تحميل تقرير الأخطاء Excel",to_excel({"Findings":f,"Examples per table":examples}),"data_quality_findings.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    rules=pd.DataFrame([
    ["الهاتف","العملاء والموظفون: 11 رقمًا يبدأ 010/011/012/015"],
    ["الرقم الضريبي","العملاء: 9 أرقام"],
    ["البريد","صيغة local@domain.suffix"],
    ["HS Code","المنتجات والإقرارات: 8 أرقام"],
    ["مطابقة HS","كود الإقرار يطابق كود منتج الشحنة المرتبطة؛ يعرض التقرير shipment_id كسجل مرتبط للمراجعة"],
    ["القيم","الكميات والأوزان والقيم المالية غير سالبة"],
    ["التواريخ","الوصول بعد/في تاريخ الشحن، والاستحقاق بعد/في تاريخ الإصدار، والتواريخ التاريخية ليست مستقبلية"],
    ["إجمالي الفاتورة","amount + tax_amount = total_amount بهامش 0.01"],
    ["التكرار الحرفي","تطابق كل الأعمدة باستثناء id"],
    ["المفاتيح التجارية","تكرار shipment_no أو invoice_no أو declaration_no يُعرض للمراجعة مع رقم السجل المقابل؛ التكرار وحده لا يثبت تكرار السجل"]],columns=["القاعدة","المعيار"])
    st.subheader("القواعد ومعاييرها");st.dataframe(rules,width="stretch",hide_index=True)
    st.caption("القواعد منطقية عامة وفق حقول قاعدة البيانات؛ يجب مراجعة سياسة العمل عند اختلافها.")

elif page=="Duplicate Detection":
    st.header("اكتشاف التكرار")
    threshold=st.slider("حد التشابه (%)",50,100,85,1)
    method=st.selectbox("خوارزمية التشابه",["Jaro-Winkler","Levenshtein","Trigram","Maximum of the three"])
    st.caption("تُفحص العملاء والموردون والمنتجات والموظفون فقط. لا تُعرض الصفوف المتطابقة بالكامل هنا لأنها تظهر في تقرير التكرار الحرفي. المرشح القوي يحتاج تطابق مُعرّف مستقل؛ أما تشابه الاسم وحده فيُعرض بحد أكثر تحفظًا وبوصفه غير مؤكد.")
    st.markdown("**طريقة الحساب:** تُطبّع الأسماء ثم تُحسب Levenshtein أو Jaro-Winkler أو Trigram. للعملاء والموردين والموظفين يلزم تطابق مُعرّف مستقل لرفع المرشح إلى أولوية عالية. للمنتجات لا يُعامل HS Code كمعرّف فريد؛ يلزم تشابه اسم مرتفع مع تطابق الفئة والوحدة، مع استبعاد اختلافات المواصفات الجوهرية مثل وزن العبوة ودرجة المنتج، حتى لو ظهرت المواصفة في الاسم العربي فقط أو الإنجليزي فقط. تُجمع مقارنة الاسم العربي والإنجليزي في زوج واحد حتى لا يتكرر الزوج نفسه. كل المرشحين للمراجعة البشرية فقط، ولا يحدث دمج تلقائي.")
    st.subheader("التكرار الحرفي في كل جدول")
    st.dataframe(pd.DataFrame([{"table":t,"duplicate_records":len(x),"duplicate_groups":int(x.duplicate_group.nunique()) if not x.empty else 0} for t,x in exact_by.items()]),width="stretch",hide_index=True)
    t=st.selectbox("تفاصيل التكرارات الحرفية",["All"]+tables)
    e=exact_all if t=="All" else exact_all[exact_all.table==t] if not exact_all.empty else pd.DataFrame()
    st.dataframe(disp(e),width="stretch",hide_index=True)
    st.subheader("الأسماء المتشابهة — العملاء والموردون والمنتجات والموظفون")
    near_key=f"{NEAR_DUPLICATE_ALGO_VERSION}|{threshold}|{method}"
    if "egypttrade_near_cache" not in st.session_state:
        st.session_state["egypttrade_near_cache"]={}
    if near_key not in st.session_state["egypttrade_near_cache"]:
        with st.spinner("حساب أزواج التشابه لأول مرة لهذا الحد..."):
            near_parts=[near_pairs(t,data[t],threshold,method,NEAR_DUPLICATE_ALGO_VERSION) for t in NAME_COLS if t in data]
            st.session_state["egypttrade_near_cache"][near_key]=pd.concat([x for x in near_parts if not x.empty],ignore_index=True) if any(not x.empty for x in near_parts) else pd.DataFrame()
    near=st.session_state["egypttrade_near_cache"][near_key]
    st.metric("أزواج مرشحة",len(near))
    if not near.empty:
        st.dataframe(disp(near.sort_values("similarity_percentage",ascending=False)),width="stretch",hide_index=True)
        if "compared_name_columns" in near.columns:
            st.caption("عمود compared_name_columns يوضح حقول الأسماء التي ساهمت في مقارنة زوج السجلات؛ يظهر كل زوج مرة واحدة فقط.")
        st.download_button("تحميل تقرير التكرار التقريبي Excel",to_excel({"Near Duplicates":near}),"near_duplicate_candidates.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("تحميل تقرير التكرار التقريبي CSV",near.to_csv(index=False).encode("utf-8-sig"),"near_duplicate_candidates.csv","text/csv")
        st.caption(f"أمثلة معروضة: {min(10,len(near))} أزواج على الأقل عند توافرها.")
    else:st.info("لا توجد أزواج تجاوزت حد التشابه.")
    st.warning("لا يتم دمج أو حذف السجلات تلقائيًا. يجب مراجعة الهوية والحقول القانونية قبل اعتبارها مكررة.")

elif page=="Spelling & Cleaning":
    st.header("مراجعة الأخطاء الإملائية وتقرير التنظيف")
    st.markdown("تُفحص الحقول المرجعية/المقيدة فقط. تُستبعد أسماء الأشخاص والشركات والأوصاف الحرة والملاحظات، ولا تُعامل اختلافات التطبيع وحدها كأخطاء. هذه اقتراحات آلية للمراجعة البشرية؛ لا تتغير قاعدة البيانات.")
    st.metric("اقتراحات التصحيح",len(spell_df))
    if not spell_df.empty:
        st.dataframe(disp(spell_df),width="stretch",hide_index=True)
        st.download_button("تحميل تقرير التنظيف CSV",spell_df.to_csv(index=False).encode("utf-8-sig"),"cleaning_suggestions.csv","text/csv")
        st.download_button("تحميل تقرير التنظيف Excel",to_excel({"Cleaning Suggestions":spell_df}),"cleaning_suggestions.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:st.info("لم يتم العثور على مرشحين للتصحيح وفق القواعد الحالية.")
    st.caption("درجة التشابه تقدير حرفي وليست احتمالًا إحصائيًا. الاقتراحات محصورة في الحقول المرجعية ولا تُطبق تلقائيًا؛ لا تتغير قاعدة البيانات.")
    st.info("لا يقترح النظام أرقام هواتف أو أرقامًا ضريبية أو قيمًا مالية بديلة؛ هذه الحقول تحتاج إلى الرجوع إلى مستند موثوق، ولا يجوز تخمين تصحيحها آليًا.")

elif page=="Trade Analytics":
    st.header("تقارير التجارة والتشغيل")
    if "egypttrade_trade_analytics" not in st.session_state:
        with st.spinner("حساب مؤشرات التجارة لأول مرة..."):
            st.session_state["egypttrade_trade_analytics"]=trade_analytics(data)
    analytics=st.session_state["egypttrade_trade_analytics"]
    titles={"by_type":"عدد الشحنات والوزن والقيمة حسب النوع (استيراد/تصدير)","monthly":"الشحنات حسب الشهر","yearly":"الشحنات حسب السنة","top_customers_by_count":"أعلى 10 عملاء حسب عدد الشحنات بعد تجميع الأسماء المتطابقة بعد التطبيع","top_customers_by_value":"أعلى 10 عملاء حسب قيمة الشحنات بعد تجميع الأسماء المتطابقة بعد التطبيع","top_suppliers":"أعلى 10 موردين","origin_country":"الشحنات المستوردة حسب بلد المنشأ","top_products":"أعلى 10 منتجات حسب الشحنات","category":"الشحنات حسب فئة المنتج","payments_method":"المدفوعات حسب الطريقة والنسبة","payments_bank_name":"المدفوعات حسب البنك والنسبة"}
    for k,title in titles.items():
        st.subheader(title);df=analytics.get(k,pd.DataFrame())
        if df.empty:st.info("لا توجد بيانات كافية أو الحقول اللازمة غير متاحة.")
        else:
            st.dataframe(disp(df),width="stretch",hide_index=True)
            c1,c2=st.columns(2)
            c1.download_button(f"تحميل {title} CSV",df.to_csv(index=False).encode("utf-8-sig"),f"{k}.csv","text/csv",key="download_"+k)
            c2.download_button(f"تحميل {title} Excel",to_excel({k:df}),f"{k}.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="download_xlsx_"+k)

    st.divider()
    st.subheader("اختبارات مطابقة التحليلات مع البيانات الأصلية")
    reconciliation = analytics_reconciliation(data, analytics)
    if reconciliation.empty:
        st.info("لا توجد بيانات كافية لإجراء اختبارات المطابقة.")
    else:
        st.dataframe(disp(reconciliation), width="stretch", hide_index=True)
        passed = int((reconciliation["status"] == "PASS").sum())
        checked = int(len(reconciliation))
        st.metric("اختبارات المطابقة الناجحة", f"{passed}/{checked}")
        st.download_button("تحميل تقرير مطابقة التحليلات Excel",
                           to_excel({"Reconciliation": reconciliation}),
                           "analytics_reconciliation.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


elif page=="AI Anomaly Detection":
    st.header("AI Anomaly Detection")
    st.caption("اكتشاف السجلات غير المعتادة باستخدام Isolation Forest — النتائج مؤشرات للمراجعة وليست إثباتًا للاحتيال أو الخطأ.")

    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        st.error("مكتبة scikit-learn غير مثبتة. افتحي Terminal داخل بيئة المشروع ونفّذي: python -m pip install scikit-learn")
        st.stop()

    anomaly_tables = [t for t in tables if t in data and not data[t].empty]
    if not anomaly_tables:
        st.info("لا توجد جداول تحتوي على بيانات للتحليل.")
    else:
        preferred = "shipments" if "shipments" in anomaly_tables else anomaly_tables[0]
        selected_anomaly_table = st.selectbox(
            "اختاري جدول التحليل", anomaly_tables,
            index=anomaly_tables.index(preferred), key="anomaly_table"
        )
        source_df = data[selected_anomaly_table].copy()
        st.write(f"عدد السجلات: **{len(source_df):,}** | عدد الأعمدة: **{len(source_df.columns)}**")
        contamination = st.slider(
            "النسبة المتوقعة للسجلات الشاذة (%)", min_value=1, max_value=15,
            value=5, step=1, key="anomaly_contamination"
        ) / 100.0
        run_anomaly = st.button("ابدئي اكتشاف الحالات الشاذة", type="primary", key="run_anomaly_detection")

        if run_anomaly:
            features = pd.DataFrame(index=source_df.index)
            excluded_tokens = ("id", "_no", "code", "phone", "mobile", "tax", "email")
            numeric_cols = []
            date_cols = []
            categorical_cols = []

            for col in source_df.columns:
                name = str(col).lower()
                if any(token in name for token in excluded_tokens) or name == "id":
                    continue
                series = source_df[col]
                if pd.api.types.is_bool_dtype(series):
                    features[col] = series.astype(float)
                    numeric_cols.append(col)
                elif pd.api.types.is_numeric_dtype(series):
                    converted = pd.to_numeric(series, errors="coerce")
                    if converted.notna().sum() >= max(5, int(len(source_df) * 0.2)) and converted.nunique(dropna=True) > 1:
                        features[col] = converted
                        numeric_cols.append(col)
                elif any(token in name for token in ("date", "_at", "time")):
                    dates = pd.to_datetime(series, errors="coerce")
                    if dates.notna().sum() >= max(5, int(len(source_df) * 0.2)):
                        features[col + "_year"] = dates.dt.year
                        features[col + "_month"] = dates.dt.month
                        features[col + "_day"] = dates.dt.day
                        date_cols.append(col)
                elif 2 <= series.nunique(dropna=True) <= 20:
                    categorical_cols.append(col)
                    frequencies = series.fillna("[missing]").astype(str).value_counts(normalize=True)
                    features[col + "_frequency"] = series.fillna("[missing]").astype(str).map(frequencies)

            # Remove columns that carry no usable information, then impute missing values.
            features = features.replace([float("inf"), float("-inf")], pd.NA)
            features = features.loc[:, features.nunique(dropna=True) > 1]
            features = features.apply(pd.to_numeric, errors="coerce")
            usable_cols = [c for c in features.columns if features[c].notna().sum() >= max(5, int(len(source_df) * 0.2))]
            features = features[usable_cols]

            if len(source_df) < 20:
                st.warning("يحتاج النموذج إلى 20 سجلًا على الأقل للحصول على نتيجة أولية معقولة.")
            elif features.empty or len(features.columns) == 0:
                st.warning("لم يتم العثور على أعمدة رقمية أو حقول قابلة للتحليل في هذا الجدول.")
            else:
                features = features.fillna(features.median()).fillna(0)
                model = IsolationForest(
                    n_estimators=200, contamination=contamination,
                    random_state=42, n_jobs=-1
                )
                labels = model.fit_predict(features)
                scores = -model.score_samples(features)
                results = source_df.copy()
                results["anomaly_status"] = ["Anomaly" if x == -1 else "Normal" for x in labels]
                results["anomaly_score"] = scores

                # Explain each flagged shipment with transparent, data-based indicators.
                # These are diagnostic clues, not native Isolation Forest feature attributions.
                if selected_anomaly_table == "shipments":
                    column_labels = {
                        "quantity": "الكمية", "unit_price_usd": "سعر الوحدة بالدولار",
                        "weight_kg": "الوزن بالكيلوجرام", "ship_date": "تاريخ الشحن",
                        "arrival_date": "تاريخ الوصول", "shipment_type": "نوع الشحنة",
                        "origin_country": "بلد المنشأ", "destination_country": "بلد الوصول",
                        "status": "حالة الشحنة", "cargo_description": "وصف الشحنة",
                    }
                else:
                    column_labels = {c: str(c) for c in source_df.columns}

                def explain_anomaly(row_index):
                    row = source_df.loc[row_index]
                    clues = []

                    # Hard data-quality checks for shipment values.
                    for col in ("quantity", "unit_price_usd", "weight_kg"):
                        if col in source_df.columns and pd.notna(row[col]) and float(row[col]) < 0:
                            clues.append(f"{column_labels.get(col, col)} قيمة سالبة ({row[col]})")

                    # Compare numeric values with the dataset distribution using IQR fences.
                    for col in numeric_cols:
                        if col not in source_df.columns or col in ("id",):
                            continue
                        vals = pd.to_numeric(source_df[col], errors="coerce").dropna()
                        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
                        if len(vals) < 5 or pd.isna(value):
                            continue
                        q1, q3 = vals.quantile([0.25, 0.75])
                        iqr = q3 - q1
                        if iqr > 0:
                            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                            if value < low:
                                clues.append(f"{column_labels.get(col, col)} أقل من النطاق المعتاد (القيمة {value:,.2f})")
                            elif value > high:
                                clues.append(f"{column_labels.get(col, col)} أعلى من النطاق المعتاد (القيمة {value:,.2f})")

                    # Check shipment chronology explicitly.
                    if {"ship_date", "arrival_date"}.issubset(source_df.columns):
                        ship_dt = pd.to_datetime(row.get("ship_date"), errors="coerce")
                        arrival_dt = pd.to_datetime(row.get("arrival_date"), errors="coerce")
                        if pd.notna(ship_dt) and pd.notna(arrival_dt) and arrival_dt < ship_dt:
                            clues.append("تاريخ الوصول أسبق من تاريخ الشحن")

                    # Rare categorical values can indicate unusual categories or inconsistent entry.
                    for col in categorical_cols:
                        if col not in source_df.columns or pd.isna(row[col]):
                            continue
                        freq = source_df[col].astype(str).value_counts(normalize=True).get(str(row[col]), 0)
                        if freq <= 0.01:
                            clues.append(f"{column_labels.get(col, col)} قيمة نادرة في البيانات ({row[col]})")

                    if clues:
                        return "؛ ".join(clues[:3])

                    # A multivariate anomaly can arise from a combination of values even when
                    # no single value crosses a univariate outlier threshold.
                    deviations = []
                    for feature_col in features.columns:
                        vals = pd.to_numeric(features[feature_col], errors="coerce").dropna()
                        if len(vals) < 5:
                            continue
                        med = vals.median()
                        q1, q3 = vals.quantile([0.25, 0.75])
                        scale = (q3 - q1) / 1.349
                        if not scale or pd.isna(scale):
                            scale = vals.std()
                        value = features.loc[row_index, feature_col]
                        if pd.notna(value) and scale and pd.notna(scale):
                            deviations.append((abs(float(value) - float(med)) / float(scale), feature_col, value, med))
                    deviations.sort(reverse=True)
                    if deviations:
                        names = [column_labels.get(col, col.replace("_year", " (السنة)").replace("_month", " (الشهر)").replace("_day", " (اليوم)")) for _, col, _, _ in deviations[:2]]
                        return "اختلاف ناتج عن اجتماع عدة خصائص؛ أبرزها: " + " و ".join(names)
                    return "النمط العام للسجل مختلف عن بقية السجلات وفق النموذج؛ يلزم فحصه يدويًا"

                results["anomaly_reason"] = ""
                anomaly_mask = results["anomaly_status"] == "Anomaly"
                results.loc[anomaly_mask, "anomaly_reason"] = [
                    explain_anomaly(idx) for idx in results.index[anomaly_mask]
                ]
                anomalies = results[results["anomaly_status"] == "Anomaly"].sort_values("anomaly_score", ascending=False)
                st.session_state["egypttrade_anomaly_result"] = {
                    "table": selected_anomaly_table,
                    "results": results,
                    "anomalies": anomalies,
                    "features": list(features.columns),
                    "contamination": contamination,
                }

        result_bundle = st.session_state.get("egypttrade_anomaly_result")
        if result_bundle and result_bundle.get("table") == selected_anomaly_table:
            results = result_bundle["results"]
            anomalies = result_bundle["anomalies"]
            normal_count = int((results["anomaly_status"] == "Normal").sum())
            anomaly_count = int(len(anomalies))
            m1, m2, m3 = st.columns(3)
            m1.metric("إجمالي السجلات", f"{len(results):,}")
            m2.metric("حالات تستحق المراجعة", f"{anomaly_count:,}")
            m3.metric("السجلات الطبيعية", f"{normal_count:,}")
            st.subheader("توزيع النتائج")
            chart_df = results["anomaly_status"].value_counts().rename_axis("status").reset_index(name="count")
            st.plotly_chart(px.pie(chart_df, names="status", values="count", hole=.45), use_container_width=True)
            st.subheader("السجلات المكتشفة كحالات شاذة")
            if anomalies.empty:
                st.success("لم يحدد النموذج حالات شاذة في هذه الجولة.")
            else:
                preferred_cols = [c for c in ["id", "shipment_no", "quantity", "unit_price_usd", "weight_kg", "ship_date", "arrival_date", "anomaly_score", "anomaly_reason"] if c in anomalies.columns]
                st.dataframe(disp(anomalies[preferred_cols]), use_container_width=True, hide_index=True)
                st.caption("سبب الشذوذ عبارة عن مؤشرات محسوبة من القيم وتوزيع البيانات؛ وقد يكون الشذوذ ناتجًا عن اجتماع أكثر من خاصية، وليس حكمًا نهائيًا بوجود خطأ.")
                st.download_button(
                    "تحميل الحالات الشاذة CSV",
                    anomalies.to_csv(index=False).encode("utf-8-sig"),
                    f"{selected_anomaly_table}_anomalies.csv", "text/csv",
                    key="download_anomalies_csv"
                )
            with st.expander("تفاصيل إعداد النموذج"):
                st.write("الخوارزمية: Isolation Forest | عدد الأشجار: 200 | Random state: 42")
                st.write(f"نسبة الشذوذ المحددة: {result_bundle['contamination']:.0%}")
                st.write("الخصائص المستخدمة:")
                st.write(", ".join(result_bundle["features"]))
                st.caption("Anomaly score الأعلى يعني أن السجل أكثر اختلافًا وفقًا للنموذج. راجعي السجلات قبل اتخاذ أي قرار.")

elif page=="PDF Knowledge Base":
    st.header("مكتبة PDF")
    st.caption("استخراج النص والبحث، أو توليد محتوى جديد بالاعتماد على ملفات PDF — مع OCR تلقائي للصفحات المصورة.")
    from pathlib import Path
    from rag_fast import FastPDFRAG
    from local_generator import LocalGenerator, model_status

    pdf_dir = Path("files/pdfs")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    if "egypttrade_pdf_rag_fast" not in st.session_state:
        st.session_state["egypttrade_pdf_rag_fast"] = FastPDFRAG(pdf_dir)
    pdf_rag = st.session_state["egypttrade_pdf_rag_fast"]

    uploads = st.file_uploader("ارفعي ملفات PDF", type=["pdf"], accept_multiple_files=True, key="pdf_upload_v21")
    if uploads:
        saved = []
        for up in uploads:
            safe_name = re.sub(r"[^\w.\- ]+", "_", Path(up.name).name).strip() or "document.pdf"
            if not safe_name.lower().endswith(".pdf"):
                safe_name += ".pdf"
            (pdf_dir / safe_name).write_bytes(up.getvalue())
            saved.append(safe_name)
        st.success("تم حفظ الملفات: " + "، ".join(saved))
        st.session_state.pop("egypttrade_pdf_rag_fast", None)
        st.rerun()

    pdf_files = pdf_rag.files()
    if not pdf_files:
        st.info("ارفعي ملف PDF للبدء.")
    else:
        names = [x["name"] for x in pdf_files]
        selected_pdf = st.selectbox("الملف المستخدم", names, key="pdf_selected_v21")
        st.caption(f"عدد الملفات: {len(pdf_files)}")

        st.subheader("1) استخراج النص أو البحث")
        st.write("اكتبي كلمة أو جملة. سيبحث النظام في النص المستخرج من PDF، بما في ذلك الصفحات التي عالجها OCR.")
        extract_query = st.text_input("الكلمة أو الجملة المراد البحث عنها", key="pdf_extract_query_v21")
        if st.button("استخراج النص / البحث", key="pdf_extract_button_v21", type="primary"):
            with st.spinner("جاري فهرسة الملف واستخراج النص..."):
                # Exact phrase first; if no literal match, use TF-IDF similarity.
                found = pdf_rag.exact_search(extract_query, limit=30, filename=selected_pdf) if extract_query.strip() else []
                if not found and extract_query.strip():
                    found = pdf_rag.semantic_search(extract_query, k=8, filename=selected_pdf)
                if not extract_query.strip():
                    # Empty query means show the first few indexed pages from selected PDF.
                    pdf_rag._refresh(selected_pdf)
                    found = [
                        {**item, "snippet": item["text"][:1200]}
                        for item in pdf_rag._items
                    ][:8]
                else:
                    found = [x for x in found if x.get("file") == selected_pdf]
            if not found:
                st.warning("لم يتم العثور على نص مطابق أو مقاطع قريبة في الملف المختار.")
            else:
                st.success(f"تم العثور على {len(found)} مقطعًا.")
                import html as _html
                for item in found:
                    with st.container(border=True):
                        st.markdown(f"**📄 {item['file']} — الصفحة {item['page']}**")
                        snippet = item.get("snippet", item.get("text", ""))
                        if "match_start" in item:
                            a, n = item["match_start"], item["match_len"]
                            body = (_html.escape(snippet[:a]) + "<mark>" + _html.escape(snippet[a:a+n])
                                    + "</mark>" + _html.escape(snippet[a+n:]))
                            st.markdown(f'<div class="ai-answer">…{body}…</div>', unsafe_allow_html=True)
                        else:
                            st.write(snippet)
                        if item.get("ocr"):
                            st.caption("هذه الصفحة استُخرج نصها باستخدام OCR.")
                        if "score" in item:
                            st.caption(f"درجة التشابه: {item['score']}")

        st.divider()
        st.subheader("2) توليد محتوى من PDF")
        st.write("اكتبي نوع المحتوى الذي تريدينه؛ سيصوغ النموذج إجابة جديدة اعتمادًا على المقاطع المسترجعة من الملف.")
        answer_lang_label = st.radio(
            "لغة الإجابة", ["العربية", "English (أدق مع الملفات الإنجليزية)"],
            horizontal=True, key="pdf_answer_lang_v4",
        )
        answer_lang = "en" if answer_lang_label.startswith("English") else "ar"
        generation_request = st.text_area(
            "مثال: اكتب ملخصًا أكاديميًا يشرح المشكلة والمنهجية والنتائج",
            key="pdf_generation_request_v21", height=90
        )
        ready, status = model_status()
        if not ready:
            st.warning("التوليد المحلي غير جاهز بعد. " + status)
        elif "1.5B" in status:
            st.caption("💡 نموذج 1.5B صغير على الكتابة بالعربية؛ نموذج Qwen2.5-3B أو 7B يعطي صياغة أدق بكثير.")
        if st.button("توليد محتوى من PDF", key="pdf_generate_button_v21", type="primary", disabled=not ready):
            if not generation_request.strip():
                st.warning("اكتبي المطلوب أولًا.")
            else:
                retrieval_started = time.perf_counter()
                is_summary = any(w in generation_request.casefold() for w in SUMMARY_WORDS)
                with st.spinner("1/2 — تجهيز المقاطع من الملف المختار..."):
                    if is_summary:
                        # A summary needs the whole document, not the 5 pages most similar to the word "summary".
                        passages = pdf_rag.summary_context(selected_pdf)
                    else:
                        passages = pdf_rag.answer_evidence(generation_request, k=5, filename=selected_pdf)
                        seen_pages, unique = set(), []
                        for item in passages:
                            if item.get("page") not in seen_pages:
                                seen_pages.add(item.get("page")); unique.append(item)
                        passages = unique[:5]
                retrieval_seconds = time.perf_counter() - retrieval_started

                if not passages:
                    st.warning("لم أجد مقاطع كافية في الملف المختار لتوليد إجابة موثوقة.")
                else:
                    context = "\n\n".join(f"[الصفحة {x['page']}]\n{x['text']}" for x in passages)
                    try:
                        generator = get_local_generator()
                        generation_started = time.perf_counter()
                        with st.chat_message("assistant", avatar="📝"):
                            with st.spinner("النموذج يكتب الإجابة..."):
                                answer = stream_markdown(
                                    generator.stream_pdf_answer(generation_request, context, max_tokens=500,
                                                                answer_lang=answer_lang),
                                    ltr=(answer_lang == "en"),
                                )
                        generation_seconds = time.perf_counter() - generation_started
                        st.session_state["pdf_last_answer"] = answer
                        pages_used = sorted({x["page"] for x in passages})
                        with st.expander(f"📚 المصادر — {len(pages_used)} صفحة من {selected_pdf}"):
                            for x in passages[:12]:
                                st.markdown(f"**الصفحة {x['page']}**" + (" (OCR)" if x.get("ocr") else ""))
                                st.caption(x["text"][:400] + "…")
                        st.caption(f"⏱️ البحث: {retrieval_seconds:.1f} ث | التوليد: {generation_seconds:.1f} ث")
                    except Exception as exc:
                        st.error("تعذر تشغيل النموذج المحلي.")
                        st.exception(exc)

elif page=="AI Assistant":
    st.header("مساعد EgyptTradeAI")
    st.caption("مساعد محلي يولّد إجابات جديدة بالاعتماد على ملخصات قاعدة البيانات الحالية. لا يستخدم Gemini أو Ollama أو API خارجي.")
    from local_generator import LocalGenerator, model_status

    ready, status = model_status()
    if not ready:
        st.warning("التوليد المحلي غير جاهز بعد. " + status)

    # Build a strictly grounded, compact analytical snapshot. Numeric facts are
    # calculated by Python; the LLM is only asked to explain them.
    quality_cols = [c for c in [
        "table", "total_records", "records_with_errors", "error_percentage",
        "error_instances", "quality_score"
    ] if c in summary.columns]

    quality_view = summary[quality_cols].copy() if quality_cols else pd.DataFrame()
    if not quality_view.empty:
        quality_view = quality_view.sort_values("error_percentage", ascending=False)

    issue_counts = (
        all_findings.groupby("issue_type").size().sort_values(ascending=False)
        if not all_findings.empty else pd.Series(dtype="int64")
    )
    issue_lines = [f"- {str(kind)}: {int(count)} حالة خطأ" for kind, count in issue_counts.items()]

    if not all_findings.empty and {"table", "record_id"}.issubset(all_findings.columns):
        affected_by_table = all_findings.groupby("table")["record_id"].nunique()
    else:
        affected_by_table = pd.Series(dtype="int64")

    quality_lines = []
    if not quality_view.empty:
        for _, row in quality_view.iterrows():
            quality_lines.append(
                f"- {row.get('table')}: إجمالي السجلات={int(row.get('total_records', 0))}, "
                f"السجلات المتأثرة={int(row.get('records_with_errors', 0))}, "
                f"نسبة التأثر={float(row.get('error_percentage', 0)):.2f}%, "
                f"حالات الأخطاء={int(row.get('error_instances', 0))}, "
                f"درجة الجودة={float(row.get('quality_score', 0)):.2f}/100"
            )

    # top_columns is the authoritative list of columns flagged by the checker.
    top_column_lines = []
    allowed_columns = set()
    if isinstance(top_columns, pd.DataFrame) and not top_columns.empty:
        for _, row in top_columns.head(10).iterrows():
            table_value = str(row.get("table", ""))
            column_value = str(row.get("column", ""))
            count_value = row.get("error_instances", row.get("count", 0))
            if table_value and column_value:
                allowed_columns.add(f"{table_value}.{column_value}")
                top_column_lines.append(
                    f"- {table_value}.{column_value}: {int(count_value)} حالة"
                )

    affected_unique = int(all_findings[["table", "record_id"]].drop_duplicates().shape[0]) if not all_findings.empty else 0
    total_issue_instances = int(len(all_findings))
    overall_pct = (affected_unique / int(all_records) * 100) if all_records else 0.0

    context_parts = [
        "قاعدة البيانات: egypt_trade_db.",
        "وضع الاتصال: قراءة فقط (SELECT-only). لا يمكن تعديل البيانات.",
        f"إجمالي السجلات في كل الجداول: {int(all_records)}.",
        f"إجمالي السجلات المتأثرة الفريدة عبر الجداول: {affected_unique}.",
        f"نسبة السجلات المتأثرة من إجمالي السجلات: {overall_pct:.2f}%.",
        f"إجمالي حالات الأخطاء المكتشفة: {total_issue_instances}.",
        "تنبيه: السجل المتأثر يُحسب مرة واحدة في نسبة التأثر حتى لو احتوى على أكثر من حالة خطأ. عدد حالات الأخطاء ليس عدد السجلات المتأثرة.",
        "ملخص جودة الجداول (مرتّب من الأعلى نسبة تأثر إلى الأقل):\n" + ("\n".join(quality_lines) if quality_lines else "غير متاح"),
        "عدد حالات كل نوع من الأخطاء:\n" + ("\n".join(issue_lines) if issue_lines else "لا توجد أخطاء مسجلة."),
        "أكثر الأعمدة التي رصد الفاحص فيها أخطاء (هذه فقط أسماء الأعمدة المؤكدة في السياق):\n" + ("\n".join(top_column_lines) if top_column_lines else "غير متاح"),
        "قواعد تفسير النتائج:",
        "- Duplicate: تطابق كامل في جميع الأعمدة باستثناء id.",
        "- Repeated business key: تكرار مفتاح تجاري؛ مؤشر للمراجعة وليس إثباتًا أن السجلين نسختان متطابقتان.",
        "- لا تستنتج أسماء أعمدة أو سجلات أو أمثلة غير مذكورة صراحةً في السياق.",
        "- لا تنسب نوع خطأ إلى عمود بعينه إلا إذا كان العمود ظاهرًا في قائمة الأعمدة أعلاه.",
        "- عند طلب التوصيات، اقترح مراجعة بشرية والتحقق من المصدر قبل أي تعديل. لا تقترح حذفًا أو دمجًا تلقائيًا.",
    ]
    from data_tools import route as data_route, profile_context
    context_parts.insert(6, "حقائق كل جدول (عدد السجلات، الأعمدة، القيم المفقودة لكل عمود):\n" + profile_context(data))
    db_context = "\n\n".join(context_parts)

    if "egypttrade_ai_chat_v21" not in st.session_state:
        st.session_state["egypttrade_ai_chat_v21"] = []
    for msg in st.session_state["egypttrade_ai_chat_v21"]:
        with st.chat_message(msg["role"]):
            st.markdown(fix_bidi(msg["content"]))

    def _deterministic_quality_answer():
        """Render exact quality facts from pandas; do not ask the LLM to recount them."""
        parts = ["## ملخص جودة البيانات في قاعدة البيانات\n"]
        parts.append(
            f"- إجمالي السجلات: **{int(all_records):,}**.\n"
            f"- السجلات المتأثرة الفريدة: **{affected_unique:,}** "
            f"({overall_pct:.2f}% من إجمالي السجلات).\n"
            f"- إجمالي حالات الأخطاء: **{total_issue_instances:,}**.\n"
            "\nملاحظة: قد يحتوي السجل الواحد على أكثر من خطأ؛ لذلك يختلف عدد السجلات المتأثرة عن عدد حالات الأخطاء.\n"
        )

        parts.append("### أولًا: أنواع الأخطاء\n")
        if issue_counts.empty:
            parts.append("لا توجد أخطاء مسجلة حاليًا.\n")
        else:
            for kind, count in issue_counts.items():
                parts.append(f"- **{kind}**: {int(count):,} حالة.\n")

        parts.append("\n### ثانيًا: أكثر الجداول تأثرًا\n")
        if not quality_view.empty:
            for _, row in quality_view.iterrows():
                parts.append(
                    f"- **{row.get('table')}**: {float(row.get('error_percentage', 0)):.2f}% "
                    f"({int(row.get('records_with_errors', 0)):,} من "
                    f"{int(row.get('total_records', 0)):,} سجلًا).\n"
                )
        else:
            parts.append("بيانات نسب التأثر غير متاحة.\n")

        parts.append("\n### ثالثًا: أكثر الأعمدة التي رُصدت بها أخطاء\n")
        if top_column_lines:
            for line in top_column_lines[:10]:
                parts.append(line + "\n")
        else:
            parts.append("لا تتوفر تفاصيل الأعمدة.\n")

        parts.append(
            "\n### توصيات المعالجة\n"
            "1. مراجعة المفاتيح التجارية المتكررة (`shipment_no` و`invoice_no` و`declaration_no`) "
            "والتحقق من السجلات المصدرية قبل اتخاذ قرار.\n"
            "2. فحص التكرارات المتطابقة، وعدم حذف أي سجل قبل مراجعة العلاقات المرتبطة به.\n"
            "3. مراجعة القواعد المنطقية للمبالغ والتواريخ والكميات والأوزان.\n"
            "4. توحيد تنسيقات التواريخ والأكواد والحقول النصية، ومراجعة اقتراحات التصحيح يدويًا.\n"
            "5. مطابقة أكواد HS بين الإقرارات الجمركية والمنتجات المرتبطة بالشحنات.\n\n"
            "هذه نتائج فحص للقراءة فقط؛ لم يتم تعديل أي بيانات في قاعدة البيانات."
        )
        return "".join(parts)

    prompt = st.chat_input("اسألي عن جودة البيانات أو الأخطاء أو الموردين أو الشحنات...")
    if prompt:
        st.session_state["egypttrade_ai_chat_v21"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        quality_question = any(
            term in prompt.casefold()
            for term in ["جودة البيانات", "مشكلات الجودة", "مشاكل الجودة", "الأخطاء", "اخطاء", "أخطاء", "quality", "data quality", "error types"]
        )
        exact_answer = data_route(prompt, data, AR)
        if exact_answer is not None:
            # Missing values, duplicates, counts, columns, stats: computed with pandas, never guessed.
            answer = exact_answer
            with st.chat_message("assistant"):
                st.markdown(fix_bidi(answer))
                st.caption("✅ محسوبة مباشرة من قاعدة البيانات (pandas)")
        elif quality_question:
            # Exact metrics and rankings are deterministic Python output. This prevents
            # a small local model from mixing error-type totals with column totals.
            answer = _deterministic_quality_answer()
            with st.chat_message("assistant"):
                st.markdown(fix_bidi(answer))
        elif not ready:
            answer = "النموذج المحلي غير جاهز. راجعي وجود ملف GGUF وملف llama-server.exe."
            with st.chat_message("assistant"):
                st.warning(answer)
        else:
            with st.chat_message("assistant"):
                try:
                    generator = get_local_generator()
                    started = time.perf_counter()
                    with st.spinner("جاري التفكير..."):
                        # Tokens appear on screen as soon as they are generated.
                        answer = stream_markdown(generator.stream_assistant(prompt, db_context, max_tokens=450))
                    st.caption(f"⏱️ {time.perf_counter() - started:.1f} ثانية")
                    if not str(answer).strip():
                        answer = "لم يُرجع النموذج إجابة. جرّبي إعادة صياغة السؤال."
                        st.warning(answer)
                except Exception as exc:
                    answer = f"تعذر تشغيل النموذج المحلي: {exc}"
                    st.error(answer)
        st.session_state["egypttrade_ai_chat_v21"].append({"role": "assistant", "content": answer})

    if st.button("مسح المحادثة", key="clear_ai_chat_v21"):
        st.session_state["egypttrade_ai_chat_v21"] = []
        st.rerun()

elif page=="Audit & Downloads":
    st.header("تقرير التدقيق الشامل")
    st.write("يجمع ملف Excel ملخص الجودة، جميع الأخطاء، أمثلة السجلات، التكرارات الحرفية والتقريبية، اقتراحات التنظيف، التحليلات التجارية، ومنهجية الفحص.")
    threshold=st.slider("حد التشابه لتقرير التدقيق (%)",50,100,85,1,key="audit_threshold")
    method=st.selectbox("الخوارزمية لتقرير التدقيق",["Jaro-Winkler","Levenshtein","Trigram","Maximum of the three"],key="audit_method")
    near_key=f"{NEAR_DUPLICATE_ALGO_VERSION}|{threshold}|{method}"
    if "egypttrade_near_cache" not in st.session_state:
        st.session_state["egypttrade_near_cache"]={}
    if near_key not in st.session_state["egypttrade_near_cache"]:
        with st.spinner("حساب أزواج التشابه لتقرير التدقيق..."):
            parts=[near_pairs(t,data[t],threshold,method,NEAR_DUPLICATE_ALGO_VERSION) for t in NAME_COLS if t in data]
            st.session_state["egypttrade_near_cache"][near_key]=pd.concat([x for x in parts if not x.empty],ignore_index=True) if any(not x.empty for x in parts) else pd.DataFrame()
    near=st.session_state["egypttrade_near_cache"][near_key]
    examples=(all_findings.drop_duplicates(["table","record_id"]).groupby("table",group_keys=False).head(10) if not all_findings.empty else pd.DataFrame())
    analytics=trade_analytics(data)
    type_summary=all_findings.groupby("issue_type").size().reset_index(name="error_instances") if not all_findings.empty else pd.DataFrame(columns=["issue_type","error_instances"])
    if not type_summary.empty:type_summary["percentage_of_all_errors"]=type_summary.error_instances/len(all_findings)*100
    sheets={"Quality Summary":summary,"Error Type Summary":type_summary,"All Findings":all_findings,"Examples":examples,"Top 10 Error Columns":top_columns,"Exact Duplicates":exact_all,"Near Duplicates":near,"Cleaning Suggestions":spell_df}
    sheets.update(analytics)
    sheets["Analytics Reconciliation"] = analytics_reconciliation(data, analytics)
    rules=pd.DataFrame([
    ["Affected record %","Affected unique records / total table records × 100"],
    ["Quality score","100 − affected record percentage"],
    ["Egyptian mobile","Customers and employees: 11 digits, prefixes 010/011/012/015"],
    ["Tax ID","Customers: exactly 9 digits"],
    ["Email","Basic syntactic email pattern"],
    ["HS Code","Products and customs declarations: exactly 8 digits; cross-check declaration against shipment product"],
    ["Logic","Nonnegative amounts/quantities/weights; shipment and invoice date order; invoice total arithmetic; no future business dates"],
    ["Exact duplicate","All columns except id must match; related record IDs are included where available"],
    ["Repeated business key","Repeated shipment_no, invoice_no or declaration_no is a review flag, not proof of a duplicate; related record IDs are included"],
    ["Cross-table HS mismatch","Customs declaration HS code is compared with the product HS code reached through shipment_id; shipment_id is shown as the related record"],
    ["Near duplicate",f"{method}; normalized text; threshold {threshold}%"],
    ["Spelling","One-edit typo candidates matched against curated canonical vocabularies; frequency-based guessing disabled; human review required"]],columns=["Metric or rule","Method / threshold"])
    sheets["Rules & Methodology"]=rules
    c1,c2=st.columns(2)
    c1.download_button("تحميل تقرير التدقيق الكامل Excel",to_excel(sheets),"EgyptTradeAI_Audit_Report.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("تحميل ملخص التدقيق CSV",summary.to_csv(index=False).encode("utf-8-sig"),"EgyptTradeAI_Audit_Summary.csv","text/csv")
    st.subheader("ملخص التدقيق");st.dataframe(disp(summary),width="stretch",hide_index=True)
    st.caption("يمكن فتح ملف Excel وطباعته أو حفظه بصيغة PDF. لا يجري البرنامج أي تعديل على قاعدة البيانات.")

st.divider()
st.caption("EgyptTradeAI | Read-only analysis. Database access is SELECT-only; no UPDATE, INSERT, DELETE or DDL operations.")
