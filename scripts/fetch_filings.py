"""Download the hand-picked documents in data/filings/manifest.yaml and extract page text.

Raw downloads go to data/filings/raw/ (git-ignored). Clean text, with pages
separated by form feeds, is written next to the manifest and is what gets
ingested. Only URLs listed in the manifest are fetched.

    python scripts/fetch_filings.py            # fetch anything missing
    python scripts/fetch_filings.py --force    # re-fetch everything
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.config import FILINGS_DIR  # noqa: E402
from finsight.tools.filings import html_to_pages, load_manifest  # noqa: E402

BROWSER_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _ua(url: str) -> str:
    if "sec.gov" in url:
        ua = os.environ.get("SEC_USER_AGENT", "").strip()
        if not ua or "example.com" in ua:
            raise SystemExit("Set SEC_USER_AGENT='Your Name your@email' (required by SEC EDGAR fair-access policy).")
        return ua
    return BROWSER_UA


def _between(raw: str, start: str, end: str, include_end: bool = False) -> str:
    i = raw.find(start)
    if i < 0:
        raise ValueError(f"start marker {start!r} not found")
    j = raw.find(end, i)
    if j < 0:
        raise ValueError(f"end marker {end!r} not found")
    return raw[i:j + (len(end) if include_end else 0)]


def crop(raw: str, extractor: str) -> str:
    """Keep the document body and drop site navigation."""
    if extractor == "edgar":
        return raw
    if extractor == "rbi":
        return _between(raw, "class=\"tableheader\"><b> Date :", "Press Release:", include_end=False)
    if extractor == "sec_newsroom":
        return _between(raw, "field--name-body", "The SEC appreciates")
    if extractor == "hindenburg":
        return _between(raw, "Today we reveal", "Background On Adani Group")
    raise ValueError(f"unknown extractor {extractor}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    raw_dir = FILINGS_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for entry in load_manifest():
        out = FILINGS_DIR / entry["file"]
        if out.suffix.lower() == ".pdf":
            if not out.exists():
                print(f"  ! {entry['doc_id']}: PDF must be downloaded by hand to {out}")
            continue
        if out.exists() and not args.force:
            print(f"  = {entry['doc_id']} (already present)")
            continue
        raw_path = raw_dir / f"{entry['doc_id']}.html"
        if not raw_path.exists() or args.force:
            req = urllib.request.Request(entry["url"], headers={"User-Agent": _ua(entry["url"])})
            raw_path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            time.sleep(0.3)
        raw = raw_path.read_text(encoding="utf-8", errors="ignore")
        body = crop(raw, entry["extractor"])
        if entry["extractor"] in ("rbi", "sec_newsroom"):
            body = body.split(">", 1)[-1]
        pages = html_to_pages(body)
        out.write_text("\f".join(pages), encoding="utf-8")
        print(f"  + {entry['doc_id']}: {len(pages)} pages, {sum(map(len, pages)):,} chars")


if __name__ == "__main__":
    main()
