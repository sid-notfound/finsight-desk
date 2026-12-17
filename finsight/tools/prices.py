"""Price data and the market calculators.

All numbers the system ever reports about prices are produced here, by Python.
Daily data comes from yfinance (unofficial; fine for a prototype) and is
snapshotted to `data/prices/*.csv` so replay mode works without the network.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PRICES_DIR, Company, Watchlist
from ..schemas import Evidence, MarketReport

COLUMNS = ["Close", "AdjClose", "Volume"]


def _csv_path(symbol: str, root: Path = PRICES_DIR) -> Path:
    return root / (symbol.replace("^", "IDX_").replace(".", "_") + ".csv")


def fetch_yfinance(symbol: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(symbol, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                      progress=False, auto_adjust=False, actions=False)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = pd.DataFrame({"Close": raw["Close"], "AdjClose": raw["Adj Close"], "Volume": raw["Volume"].fillna(0)})
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df.dropna(subset=["Close", "AdjClose"])


class PriceBook:
    """Daily bars per symbol, read from CSV snapshots and optionally refreshed from yfinance."""

    def __init__(self, root: Path = PRICES_DIR, live: bool = False) -> None:
        self.root = root
        self.live = live
        self._frames: dict[str, pd.DataFrame] = {}

    def frame(self, symbol: str) -> pd.DataFrame:
        if symbol not in self._frames:
            path = _csv_path(symbol, self.root)
            if path.exists():
                df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            else:
                df = pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="Date"))
            self._frames[symbol] = df.sort_index()
        return self._frames[symbol]

    def ensure(self, symbol: str, day: date, lookback_days: int = 60) -> pd.DataFrame:
        """Make sure bars covering `day` and its lookback exist; fetch live if allowed."""
        df = self.frame(symbol)
        ts = pd.Timestamp(day)
        need_start = ts - pd.Timedelta(days=lookback_days)
        covered = not df.empty and df.index.min() <= need_start and df.index.max() >= ts
        if not covered and self.live:
            fresh = fetch_yfinance(symbol, need_start.date() - timedelta(days=10), day)
            if not fresh.empty:
                df = pd.concat([df, fresh]).loc[lambda x: ~x.index.duplicated(keep="last")].sort_index()
                self._frames[symbol] = df
                self.save(symbol)
        return self._frames[symbol]

    def save(self, symbol: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        df = self._frames[symbol][COLUMNS].copy()
        df["Close"] = df["Close"].round(4)
        df["AdjClose"] = df["AdjClose"].round(4)
        df["Volume"] = df["Volume"].astype("int64")
        df.to_csv(_csv_path(symbol, self.root), index_label="Date")

    def snapshot(self, symbols: list[str], start: date, end: date) -> None:
        for s in symbols:
            fresh = fetch_yfinance(s, start, end)
            if fresh.empty:
                raise RuntimeError(f"no price data returned for {s}")
            self._frames[s] = fresh
            self.save(s)


# ---- pure calculators ----------------------------------------------------------

def _locate(df: pd.DataFrame, day: date) -> int:
    ts = pd.Timestamp(day)
    if ts not in df.index:
        raise ValueError(f"no trading bar on {day.isoformat()}")
    return int(df.index.get_loc(ts))


def daily_return_pct(df: pd.DataFrame, day: date) -> float:
    i = _locate(df, day)
    if i == 0:
        raise ValueError("no previous bar to compute a return")
    adj = df["AdjClose"].to_numpy(dtype=float)
    return (adj[i] / adj[i - 1] - 1.0) * 100.0


def window_return_pct(df: pd.DataFrame, day: date, sessions: int) -> float | None:
    """Return over the `sessions` bars before `day` (excluding the day itself)."""
    i = _locate(df, day)
    if i - 1 - sessions < 0:
        return None
    adj = df["AdjClose"].to_numpy(dtype=float)
    return (adj[i - 1] / adj[i - 1 - sessions] - 1.0) * 100.0


def volume_ratio(df: pd.DataFrame, day: date, window: int = 20) -> float | None:
    i = _locate(df, day)
    vol = df["Volume"].to_numpy(dtype=float)
    prior = vol[max(0, i - window):i]
    prior = prior[prior > 0]
    if len(prior) < max(5, window // 2) or vol[i] <= 0:
        return None
    return float(vol[i] / prior.mean())


def volatility_pct(df: pd.DataFrame, day: date, window: int = 20) -> float | None:
    """Standard deviation of daily returns over the `window` sessions before `day`."""
    i = _locate(df, day)
    adj = df["AdjClose"].to_numpy(dtype=float)
    if i - window - 1 < 0:
        return None
    rets = np.diff(adj[i - window - 1:i]) / adj[i - window - 1:i - 1] * 100.0
    return float(np.std(rets, ddof=1))


def classify_move(ret: float, excess_index: float | None, excess_sector: float | None) -> str:
    """Large index constituents drag their own sector index, so the sector test is looser."""
    if excess_index is None:
        return "unknown"
    size = max(abs(ret), 1e-9)
    if abs(excess_index) <= 0.35 * size:
        return "market-wide"
    if excess_sector is not None and abs(excess_sector) <= 0.35 * size:
        return "sector-wide"
    if abs(excess_index) >= 0.65 * size and (excess_sector is None or abs(excess_sector) >= 0.4 * size):
        return "company-specific"
    return "mixed"


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(float(x), nd)


def market_report(company: Company, day: date, book: PriceBook, watchlist: Watchlist) -> MarketReport:
    stock = book.ensure(company.ticker, day)
    ret = daily_return_pct(stock, day)
    i = _locate(stock, day)
    close = float(stock["Close"].iloc[i])
    prev_close = float(stock["Close"].iloc[i - 1])
    volume = int(stock["Volume"].iloc[i])
    vr = volume_ratio(stock, day)
    vol = volatility_pct(stock, day)
    z = ret / vol if vol else None
    r5 = window_return_pct(stock, day, 5)

    def bench(symbol: str) -> float | None:
        try:
            return daily_return_pct(book.ensure(symbol, day), day)
        except ValueError:
            return None

    idx_ret = bench(watchlist.index)
    sec_ret = bench(company.sector_index)
    ex_idx = ret - idx_ret if idx_ret is not None else None
    ex_sec = ret - sec_ret if sec_ret is not None else None
    cls = classify_move(ret, ex_idx, ex_sec)
    d = day.isoformat()

    vr_text = f", {vr:.2f}x its 20-day average volume" if vr is not None else ""
    ev = [Evidence(
        source_id=f"PX:{company.ticker}:{d}", kind="data", title=f"{company.name} daily bar {d}",
        text=(f"{company.name} ({company.ticker}) on {d}: closed at Rs {close:,.2f} against a previous close of "
              f"Rs {prev_close:,.2f}, a daily return of {ret:+.2f}%. Volume was {volume:,} shares{vr_text}."),
        published=day)]
    if idx_ret is not None:
        ev.append(Evidence(source_id=f"IDX:{watchlist.index}:{d}", kind="data", title=f"{watchlist.index_name} {d}",
                           text=f"{watchlist.index_name} ({watchlist.index}) on {d}: daily return {idx_ret:+.2f}%.", published=day))
    if sec_ret is not None:
        ev.append(Evidence(source_id=f"SEC:{company.sector_index}:{d}", kind="data", title=f"{company.sector_index_name} {d}",
                           text=f"{company.sector_index_name} ({company.sector_index}) on {d}: daily return {sec_ret:+.2f}%.", published=day))
    stat = []
    if ex_idx is not None:
        stat.append(f"Relative to the {watchlist.index_name}, {company.name} moved {ex_idx:+.2f} percentage points")
    if ex_sec is not None:
        stat.append(f"relative to the {company.sector_index_name}, {ex_sec:+.2f} percentage points")
    stat_text = "; ".join(stat) + "." if stat else ""
    if vol is not None:
        stat_text += f" Its 20-day daily volatility was {vol:.2f}%, so the move was {z:+.1f} standard deviations."
    if r5 is not None:
        stat_text += f" Over the 5 sessions before {d} the stock returned {r5:+.2f}%."
    stat_text += f" Move classification: {cls}."
    ev.append(Evidence(source_id=f"STAT:{company.ticker}:{d}", kind="data", title=f"{company.name} move statistics {d}",
                       text=stat_text.strip(), published=day))

    return MarketReport(
        ticker=company.ticker, date=day, close=round(close, 2), prev_close=round(prev_close, 2),
        return_pct=round(ret, 2), index_return_pct=_r(idx_ret), sector_return_pct=_r(sec_ret),
        excess_vs_index_pct=_r(ex_idx), excess_vs_sector_pct=_r(ex_sec), volume=volume,
        volume_ratio=_r(vr), volatility_20d_pct=_r(vol), move_zscore=_r(z, 1), classification=cls, evidence=ev,
    )
