"""Settings and watchlist loading.

Values come from environment variables (or a local .env). On Streamlit Cloud the
app copies `st.secrets` into the environment before calling `get_settings()`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FILINGS_DIR = DATA_DIR / "filings"
PRICES_DIR = DATA_DIR / "prices"
REPLAY_DIR = DATA_DIR / "replay"
EVAL_DIR = DATA_DIR / "eval"
STATE_DIR = ROOT / ".finsight"

DEFAULT_MODELS = (
    "z-ai/glm-5.3:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
)
FALLBACK_MODEL = "openrouter/free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

load_dotenv(ROOT / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str = ""
    database_url: str = ""
    models: tuple[str, ...] = DEFAULT_MODELS
    fallback_model: str = FALLBACK_MODEL
    embedder: str = "fastembed"
    max_model_calls: int = 6
    max_revisions: int = 2
    urgent_move_pct: float = 8.0
    detect_move_pct: float = 4.0
    detect_volume_ratio: float = 1.8
    sqlite_path: Path = field(default_factory=lambda: STATE_DIR / "finsight.db")
    checkpoint_path: Path = field(default_factory=lambda: STATE_DIR / "checkpoints.db")
    offline: bool = False

    @property
    def use_postgres(self) -> bool:
        return self.database_url.startswith(("postgres://", "postgresql://"))

    @property
    def llm_mode(self) -> str:
        if self.offline or not self.openrouter_api_key:
            return "offline"
        return "openrouter"

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)


def load_settings() -> Settings:
    models = tuple(m.strip() for m in _env("FINSIGHT_MODELS").split(",") if m.strip()) or DEFAULT_MODELS
    sqlite_path = Path(_env("FINSIGHT_SQLITE_PATH") or STATE_DIR / "finsight.db")
    return Settings(
        openrouter_api_key=_env("OPENROUTER_API_KEY"),
        database_url=_env("DATABASE_URL"),
        models=models,
        fallback_model=_env("FINSIGHT_FALLBACK_MODEL", FALLBACK_MODEL),
        embedder=_env("FINSIGHT_EMBEDDER", "fastembed"),
        max_model_calls=int(_env("FINSIGHT_MAX_MODEL_CALLS", "6")),
        max_revisions=int(_env("FINSIGHT_MAX_REVISIONS", "2")),
        urgent_move_pct=float(_env("FINSIGHT_URGENT_MOVE_PCT", "8.0")),
        detect_move_pct=float(_env("FINSIGHT_DETECT_MOVE_PCT", "4.0")),
        detect_volume_ratio=float(_env("FINSIGHT_DETECT_VOLUME_RATIO", "1.8")),
        sqlite_path=sqlite_path,
        checkpoint_path=sqlite_path.with_name(sqlite_path.stem + "-checkpoints.db"),
        offline=_env("FINSIGHT_OFFLINE", "0") in {"1", "true", "yes"},
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str
    sector_index: str
    sector_index_name: str


@dataclass(frozen=True)
class Watchlist:
    index: str
    index_name: str
    companies: tuple[Company, ...]

    def get(self, ticker: str) -> Company:
        for c in self.companies:
            if c.ticker == ticker:
                return c
        raise KeyError(f"{ticker} is not on the watchlist")

    @property
    def tickers(self) -> list[str]:
        return [c.ticker for c in self.companies]


@lru_cache(maxsize=4)
def load_watchlist(path: str | None = None) -> Watchlist:
    p = Path(path) if path else ROOT / "config" / "watchlist.yaml"
    raw = yaml.safe_load(p.read_text())
    return Watchlist(
        index=raw["index"],
        index_name=raw["index_name"],
        companies=tuple(Company(**c) for c in raw["companies"]),
    )
