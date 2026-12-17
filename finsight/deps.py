"""Everything an agent needs, built once and passed explicitly."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, Watchlist, get_settings, load_watchlist
from .embeddings import Embedder, get_embedder
from .llm import LLM, make_llm
from .store import Store, open_store
from .tools.prices import PriceBook


@dataclass
class Deps:
    settings: Settings
    store: Store
    embedder: Embedder
    llm: LLM
    book: PriceBook
    watchlist: Watchlist


def build_deps(settings: Settings | None = None, *, api_key: str | None = None, store: Store | None = None,
               llm: LLM | None = None, live_prices: bool = False) -> Deps:
    settings = settings or get_settings()
    store = store or open_store(settings)
    return Deps(
        settings=settings,
        store=store,
        embedder=get_embedder(settings.embedder),
        llm=llm or make_llm(settings, store, api_key=api_key),
        book=PriceBook(live=live_prices),
        watchlist=load_watchlist(),
    )
