"""Snapshot daily prices for the watchlist and its benchmarks into data/prices/.

    python scripts/snapshot_prices.py --start 2022-10-01 --end 2025-06-30
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.config import load_watchlist  # noqa: E402
from finsight.tools.prices import PriceBook  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-10-01")
    ap.add_argument("--end", default=date.today().isoformat())
    args = ap.parse_args()
    wl = load_watchlist()
    symbols = sorted({*wl.tickers, wl.index, *(c.sector_index for c in wl.companies)})
    book = PriceBook()
    book.snapshot(symbols, date.fromisoformat(args.start), date.fromisoformat(args.end))
    for s in symbols:
        df = book.frame(s)
        print(f"  {s:24s} {len(df):5d} bars  {df.index.min().date()} -> {df.index.max().date()}")


if __name__ == "__main__":
    main()
