"""Drive the Streamlit app headlessly: start a run, review it, inspect the trace."""

from __future__ import annotations

import datetime as dt

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from finsight.config import ROOT, get_settings


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FINSIGHT_SQLITE_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("FINSIGHT_EMBEDDER", "hash")
    monkeypatch.setenv("FINSIGHT_OFFLINE", "1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_settings.cache_clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    yield at
    get_settings.cache_clear()
    st.cache_resource.clear()


def test_full_review_flow(app):
    at = app
    at.radio(key="page").set_value("Watchlist").run()
    assert not at.exception
    assert any("Infosys" in str(df.value) for df in at.dataframe)

    at.selectbox[0].set_value(next(o for o in at.selectbox[0].options if "KOTAKBANK" in o))
    at.date_input[0].set_value(dt.date(2024, 4, 25))
    button(at, "Run analysis").click().run()
    assert not at.exception, at.exception
    assert at.session_state.page == "Brief"
    assert "Kotak" in at.markdown[0].value or any("Kotak" in s.value for s in at.subheader)
    assert any("URGENT" in e.value or "%" in e.value for e in at.error)

    button(at, "Approve brief").click().run()
    assert not at.exception, at.exception
    assert any("approved" in c.value for c in at.caption)

    at.radio(key="page").set_value("Run trace").run()
    assert not at.exception, at.exception
    agents = set(at.dataframe[0].value["agent"])
    assert {"supervisor", "market_analyst", "filings_analyst", "writer", "critic", "human"} <= agents

    at.radio(key="page").set_value("Review queue").run()
    assert not at.exception
    assert any("Nothing waiting" in s.value for s in at.success)
    assert any(e.label.startswith("Saved replays") for e in at.expander)


def test_follow_up_and_reject(app):
    at = app
    at.radio(key="page").set_value("Watchlist").run()
    at.selectbox[0].set_value(next(o for o in at.selectbox[0].options if "INFY" in o))
    at.date_input[0].set_value(dt.date(2023, 4, 17))
    button(at, "Run analysis").click().run()
    assert not at.exception, at.exception

    at.radio(key="page").set_value("Review queue").run()
    assert any("INFY" in m.value for m in at.markdown)
    at.radio(key="page").set_value("Brief").run()

    question = next(t for t in at.text_input if t.label == "Question for the desk")
    question.input("What did the company say about revenue guidance?")
    button(at, "Ask").click().run()
    assert not at.exception, at.exception
    assert any("Follow-up" in m.value or "guidance" in m.value.lower() for m in at.markdown)

    reason = next(t for t in at.text_area if t.label.startswith("Reason"))
    reason.input("Driver list ignores the guidance cut.")
    button(at, "Reject brief").click().run()
    assert not at.exception, at.exception
    assert any("rejected" in c.value for c in at.caption)
    assert any("guidance cut" in i.value for i in at.info)
