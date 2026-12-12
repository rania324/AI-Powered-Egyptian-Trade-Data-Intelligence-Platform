# -*- coding: utf-8 -*-
"""Fast, offline, per-PDF retrieval for EgyptTradeAI.

Builds an index only for the selected PDF, caches it on disk, and reuses it
between Streamlit reruns. Uses lightweight TF-IDF character n-grams.
"""
from __future__ import annotations

import hashlib
import pickle
import re
from pathlib import Path
from typing import Any


def _clean(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()


INDEX_VERSION = "v4-llm-clean"
_CITE = re.compile(r"\[\s*\d+(?:\s*[,–\-]\s*\d+)*\s*\]")
_HEADING = re.compile(r"^(\d+(\.\d+)*|[IVX]+\.)\s+\S")


def _is_figure_noise(line: str) -> bool:
    """Labels taken from diagrams (e.g. 'Add & Norm Feed Forward Positional Encoding')
    look like text to pypdf but are not sentences; they confuse a small model."""
    words = line.split()
    if not words or _HEADING.match(line):
        return False
    if re.search(r"[.!?؟:؛]$", line):
        return False
    if len(words) <= 3:
        return True
    latin = [w for w in words if re.match(r"[A-Za-z]", w)]
    if len(latin) >= 0.7 * len(words):
        title = sum(1 for w in latin if w[0].isupper())
        return title >= 0.6 * len(latin)
    return False


def clean_for_llm(raw: str) -> str:
    """Remove figure labels and citation markers like [6] or [12, 13]; keep real sentences."""
    kept = []
    for line in (raw or "").splitlines():
        line = _CITE.sub("", _clean(line)).strip()
        if line and not _is_figure_noise(line):
            kept.append(line)
    text = " ".join(kept)
    text = re.sub(r"-\s+(?=[a-z])", "", text)   # join words split by end-of-line hyphens
    text = re.sub(r"\s+([.,;:!?؟،])", r"\1", text)   # space left where [6] was removed
    return re.sub(r"\s+", " ", text).strip()


def _sentences(text: str):
    parts = re.split(r"(?<=[.!?؟])\s+|(?<=\n)", text or "")
    return [part.strip() for part in parts if len(part.strip()) >= 35]


class FastPDFRAG:
    """Selected-file PDF retrieval with persistent per-file indexes."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.folder.parent / ".egypttrade_pdf_index"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._active_file: str | None = None
        self._items: list[dict[str, Any]] = []
        self._vectorizer = None
        self._matrix = None
        self._signature = None

    def files(self):
        return [
            {"name": path.name, "size_kb": round(path.stat().st_size / 1024, 1)}
            for path in sorted(self.folder.glob("*.pdf"))
        ]

    def _signature_for(self, path: Path):
        stat = path.stat()
        return (path.name, stat.st_mtime_ns, stat.st_size, INDEX_VERSION)

    def _cache_path_for(self, path: Path) -> Path:
        key = hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{key}.pkl"

    def _load_file_pages(self, path: Path):
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        items = []
        for page_no, page in enumerate(reader.pages, 1):
            raw = page.extract_text() or ""
            page_text = _clean(raw)
            if page_text:
                items.append({
                    "file": path.name,
                    "page": page_no,
                    "text": page_text,                 # used for search
                    "llm_text": clean_for_llm(raw) or page_text,  # sent to the model
                    "ocr": False,
                })
        return items

    def _refresh(self, filename: str):
        """Load/build an index for one PDF only; do not scan unrelated PDFs."""
        path = (self.folder / Path(filename).name).resolve()
        if path.parent != self.folder or not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError("PDF file not found")

        signature = self._signature_for(path)
        if self._active_file == path.name and self._signature == signature and self._matrix is not None:
            return

        cache_path = self._cache_path_for(path)
        cached = None
        if cache_path.exists():
            try:
                with cache_path.open("rb") as stream:
                    cached = pickle.load(stream)
            except Exception:
                cached = None

        if cached and cached.get("signature") == signature:
            self._items = cached.get("items", [])
            self._vectorizer = cached.get("vectorizer")
            self._matrix = cached.get("matrix")
        else:
            self._items = self._load_file_pages(path)
            self._vectorizer = self._matrix = None
            if self._items:
                from sklearn.feature_extraction.text import TfidfVectorizer

                corpus = [item["text"] for item in self._items]
                # Smaller vocabulary and shorter n-grams substantially reduce
                # first-index latency while retaining Arabic/English matching.
                self._vectorizer = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    min_df=1,
                    max_features=60000,
                    sublinear_tf=True,
                    dtype="float32",
                )
                self._matrix = self._vectorizer.fit_transform(corpus)
            try:
                with cache_path.open("wb") as stream:
                    pickle.dump(
                        {
                            "signature": signature,
                            "items": self._items,
                            "vectorizer": self._vectorizer,
                            "matrix": self._matrix,
                        },
                        stream,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
            except Exception:
                # Retrieval remains usable even if the cache cannot be written.
                pass

        self._active_file = path.name
        self._signature = signature

    def exact_search(self, phrase: str, limit: int = 30, filename: str | None = None):
        """Literal phrase search. Uses the cached page text of the selected PDF
        instead of re-reading the PDF from disk on every search."""
        phrase = _clean(phrase).casefold()
        if not phrase:
            return []
        names = [Path(filename).name] if filename else [f["name"] for f in self.files()]
        hits = []
        for name in names:
            try:
                self._refresh(name)
            except Exception:
                continue
            for item in self._items:
                text = item["text"]
                folded = text.casefold()
                pos = folded.find(phrase)
                while pos >= 0:
                    start = max(0, pos - 220)
                    end = min(len(text), pos + len(phrase) + 260)
                    hits.append({**item, "snippet": text[start:end],
                                 "match_start": pos - start, "match_len": len(phrase)})
                    if len(hits) >= limit:
                        return hits
                    pos = folded.find(phrase, pos + len(phrase) + 260)
        return hits

    def summary_context(self, filename: str, max_chars: int = 6500):
        """Context for 'summarize the file' requests: spread evenly over the whole
        document (start, middle, end) instead of the few pages TF-IDF happens to rank."""
        self._refresh(filename)
        items = self._items
        if not items:
            return []
        per_page = max(350, max_chars // len(items))
        if per_page * len(items) > max_chars:
            step = max(1, round(len(items) * 350 / max_chars))
            items = items[::step]
            per_page = max_chars // len(items)
        return [{**item, "text": item.get("llm_text", item["text"])[:per_page]} for item in items]

    def semantic_search(self, query: str, k: int = 6, filename: str | None = None):
        """Rank pages from the selected file; use all files only if no file is supplied."""
        qtext = _clean(query)
        if not qtext:
            return []

        if filename:
            self._refresh(filename)
            if not self._items or self._matrix is None:
                return []
            query_vector = self._vectorizer.transform([qtext])
            scores = (self._matrix @ query_vector.T).toarray().ravel()
            order = scores.argsort()[::-1][:max(1, int(k))]
            return [
                {**self._items[int(i)], "score": round(float(scores[int(i)]), 4)}
                for i in order if scores[int(i)] > 0
            ]

        # Fallback for callers that genuinely need cross-document search.
        results = []
        for item in self.files():
            results.extend(self.semantic_search(qtext, k=k, filename=item["name"]))
        return sorted(results, key=lambda row: row.get("score", 0), reverse=True)[:max(1, int(k))]

    def answer_evidence(self, question: str, k: int = 5, filename: str | None = None):
        """Return compact evidence windows from the chosen document."""
        results = self.semantic_search(question, k=k, filename=filename)
        output = []
        for item in results:
            text = item.get("llm_text") or item["text"]
            output.append({**item, "text": text[:1300]})
        return output

    def extractive_summary(self, filename: str, max_sentences: int = 12):
        path = (self.folder / Path(filename).name).resolve()
        if path.parent != self.folder or not path.exists() or path.suffix.lower() != ".pdf":
            raise ValueError("PDF file not found")
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        all_sentences = []
        for page_no, page in enumerate(reader.pages, 1):
            text = _clean(page.extract_text() or "")
            for sentence in _sentences(text):
                all_sentences.append({"sentence": sentence, "page": page_no})
        if not all_sentences:
            return None
        from sklearn.feature_extraction.text import TfidfVectorizer
        corpus = [item["sentence"] for item in all_sentences]
        vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=30000,
            sublinear_tf=True, dtype="float32"
        )
        matrix = vectorizer.fit_transform(corpus)
        weights = matrix.sum(axis=1).A1
        chosen = sorted(sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)[:max_sentences])
        lines = [
            f"- {all_sentences[i]['sentence']} *(صفحة {all_sentences[i]['page']})*"
            for i in chosen
        ]
        return {"text": "\n".join(lines), "pages": len(reader.pages), "sentences": len(chosen)}
