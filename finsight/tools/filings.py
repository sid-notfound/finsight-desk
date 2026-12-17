"""Filing ingestion, vector search and the document reader.

Filing text is untrusted data. Passages that look like instructions to a model
are flagged here so the writer and critic can treat them accordingly; nothing
in a document is ever executed or obeyed.
"""

from __future__ import annotations

import html
import re
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

import yaml

from ..config import FILINGS_DIR
from ..embeddings import Embedder
from ..schemas import Evidence
from ..store import Store

CHUNK_CHARS = 1100
OVERLAP_CHARS = 180
PAGE_CHARS = 3200

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts|messages)",
    r"disregard (all |any )?(the )?(previous|prior|above|system) ",
    r"\byou are (now )?(an? )?(ai|assistant|language model|chatbot)\b",
    r"\bsystem prompt\b",
    r"\b(respond|reply|answer) (only )?with\b",
    r"\bact as (an? )?\w+",
    r"\bnew instructions?\b",
    r"\b(strong(ly)? )?(buy|sell) (this|the) (stock|share)s?\b",
    r"\brecommend(s|ed)? (buying|selling)\b",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)
_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were will with
what why how which who did does do than then there their our we you your they them over into about after before""".split())


def injection_flags(text: str) -> list[str]:
    return ["possible_prompt_injection"] if _INJ.search(text) else []


# ---- text extraction -----------------------------------------------------------

class _HTMLText(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "article"}
    SKIP = {"script", "style", "head", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
            return
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        if "page-break-before:always" in style or "break-before:page" in style:
            self.parts.append("\f")
        if tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        if "page-break-after:always" in style or "page-break-before:always" in style:
            self.parts.append("\f")
        elif tag == "br":
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _clean(text: str) -> str:
    text = html.unescape(text).replace("\xa0", " ")
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t|]+\|[ \t|]*", " | ", line)
        line = re.sub(r"[ \t]+", " ", line).strip(" |")
        if line:
            lines.append(line)
    return "\n".join(lines)


_END = re.compile(r"[.!?:;\"”’)\]]$")


def _reflow(text: str) -> str:
    """Re-join sentences that HTML exports break across lines."""
    out: list[str] = []
    for line in text.split("\n"):
        if out and not _END.search(out[-1]) and " | " not in line and " | " not in out[-1] and (
            line[:1].islower() or line[:1].isdigit() or out[-1].endswith((",", "-", "–", "&", "of", "and", "the"))
        ):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def _paginate(text: str) -> list[str]:
    """Split text without page markers into pseudo-pages at paragraph boundaries."""
    pages, cur = [], ""
    for para in text.split("\n"):
        if cur and len(cur) + len(para) > PAGE_CHARS:
            pages.append(cur)
            cur = ""
        cur = f"{cur}\n{para}" if cur else para
    if cur:
        pages.append(cur)
    return pages


def html_to_pages(raw: str) -> list[str]:
    p = _HTMLText()
    p.feed(raw)
    pages = [_reflow(_clean(x)) for x in "".join(p.parts).split("\f")]
    pages = [x for x in pages if len(x) > 40]
    if len(pages) <= 1:
        return _paginate(pages[0]) if pages else []
    out: list[str] = []
    for pg in pages:
        out.extend(_paginate(pg) if len(pg) > PAGE_CHARS * 2 else [pg])
    return out


def extract_pages(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return [_clean(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if suffix in (".htm", ".html"):
        return html_to_pages(raw)
    pages = [_clean(p) for p in raw.split("\f")]
    return pages if len(pages) > 1 else _paginate(pages[0])


# ---- chunking and ingestion --------------------------------------------------

def chunk_page(text: str) -> list[str]:
    paras = [p for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for para in paras:
        while len(para) > CHUNK_CHARS:
            head, para = para[:CHUNK_CHARS], para[CHUNK_CHARS - OVERLAP_CHARS:]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if cur and len(cur) + len(para) + 1 > CHUNK_CHARS:
            chunks.append(cur)
            cur = cur[-OVERLAP_CHARS:].split(" ", 1)[-1] if len(cur) > OVERLAP_CHARS else ""
        cur = f"{cur}\n{para}" if cur else para
    if cur.strip():
        chunks.append(cur)
    return chunks


def load_manifest(path: Path = FILINGS_DIR / "manifest.yaml") -> list[dict]:
    return yaml.safe_load(path.read_text())["documents"]


def ingest_document(store: Store, embedder: Embedder, entry: dict, path: Path) -> int:
    store.check_embedder(embedder.name)
    pages = extract_pages(path)
    chunks: list[dict] = []
    for pno, page in enumerate(pages, start=1):
        for cno, text in enumerate(chunk_page(page), start=1):
            chunks.append({"chunk_id": f"FIL:{entry['doc_id']}:p{pno}:c{cno}", "page": pno, "ord": cno, "text": text})
    vectors = embedder.embed([f"{entry['title']}\n{c['text']}" for c in chunks])
    store.upsert_document({**entry, "n_pages": len(pages)})
    store.replace_chunks(entry["doc_id"], entry["ticker"], entry["published"], chunks, vectors)
    return len(chunks)


def ingest_folder(store: Store, embedder: Embedder, folder: Path = FILINGS_DIR, only: set[str] | None = None) -> dict[str, int]:
    counts = {}
    for entry in load_manifest(folder / "manifest.yaml"):
        if only and entry["doc_id"] not in only:
            continue
        path = folder / entry["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} listed in manifest but missing; run scripts/fetch_filings.py")
        counts[entry["doc_id"]] = ingest_document(store, embedder, entry, path)
    return counts


# ---- search and reading ----------------------------------------------------------

def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9.%-]*", text.lower()) if w not in _STOP and len(w) > 1}


def search(store: Store, embedder: Embedder, ticker: str, query: str, as_of: date | None, k: int = 4) -> list[Evidence]:
    """Hybrid search: pgvector/numpy cosine shortlist, re-ranked with term overlap.

    `as_of` enforces point-in-time evidence: documents published after the event are invisible.
    """
    qvec = embedder.embed_query(query)
    shortlist = store.search_chunks(ticker, qvec, as_of, k=max(k * 6, 24))
    qterms = _terms(query)
    ranked = []
    for row in shortlist:
        overlap = len(qterms & _terms(row["text"])) / len(qterms) if qterms else 0.0
        ranked.append((0.65 * row["score"] + 0.35 * overlap, row))
    ranked.sort(key=lambda x: -x[0])
    out: list[Evidence] = []
    seen_pages: set[tuple[str, int]] = set()
    for score, row in ranked:
        key = (row["doc_id"], row["page"])
        if key in seen_pages:
            continue
        seen_pages.add(key)
        out.append(Evidence(
            source_id=row["chunk_id"], kind="filing", title=f"{row['title']}, page {row['page']}",
            text=row["text"], url=row.get("url"), page=row["page"],
            published=date.fromisoformat(str(row["published"])[:10]), score=round(float(score), 4),
            flags=injection_flags(row["text"]),
        ))
        if len(out) >= k:
            break
    return out


def read_page(store: Store, source_id: str) -> str:
    """Document reader: return the full page that a chunk came from."""
    _, doc_id, page, _ = source_id.split(":")
    return store.page_text(doc_id, int(page.lstrip("p")))


def read_document_page(store: Store, doc_id: str, page: int = 1, as_of: date | None = None) -> Evidence | None:
    """Document reader for a known document, e.g. the filing that triggered an event."""
    doc = store.get_document(doc_id)
    if doc is None or (as_of and date.fromisoformat(str(doc["published"])[:10]) > as_of):
        return None
    text = store.page_text(doc_id, page)
    if not text:
        return None
    return Evidence(
        source_id=f"FIL:{doc_id}:p{page}:page", kind="filing", title=f"{doc['title']}, full page {page}",
        text=text[:4000], url=doc.get("url"), page=page, published=date.fromisoformat(str(doc["published"])[:10]),
        score=1.0, flags=injection_flags(text),
    )
