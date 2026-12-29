"""Weg durch die echte App: Korrelation und Indikatoren."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.data_provider import DataProvider
from core.database import WatchlistItem, db
import ui.disclaimer_widget

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _history(ticker, period="1y", interval="1d"):
    index = pd.date_range("2026-01-01", periods=80)
    close = pd.Series(100 + np.arange(80.0) + len(ticker) * np.sin(np.arange(80)), index=index)
    return pd.DataFrame(
        {"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1000.0},
        index=index,
    )


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "db_path", tmp_path / "app.db")
    db._init_db()
    monkeypatch.setattr(ui.disclaimer_widget, "ensure_acknowledged", lambda: None)
    monkeypatch.setattr(DataProvider, "get_market_data", staticmethod(_history))
    monkeypatch.setattr(DataProvider, "get_ticker_info", staticmethod(lambda ticker: {}))
    monkeypatch.setattr(DataProvider, "get_current_price", staticmethod(lambda ticker: None))
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["selected_symbol"] = "AAPL"
    return at


def _correlation_tab(at):
    return next(tab for tab in at.tabs if "Korrelation" in tab.label)


def test_correlation_tab_reaches_the_view(app):
    db.add_to_watchlist(WatchlistItem(symbol="MSFT", name="MSFT", asset_type="stock"))
    app.run()
    assert not app.exception
    tab = _correlation_tab(app)
    assert [s.value for s in tab.subheader] == ["Historische Korrelationsmatrix"]
    assert list(tab.dataframe[0].value.columns) == ["AAPL", "MSFT"]


def test_correlation_tab_asks_for_a_second_symbol(app):
    app.run()
    assert not app.exception
    assert "mindestens zwei Symbole" in _correlation_tab(app).info[0].value


@pytest.mark.parametrize("others, columns", [(["TOT"], None), (["MSFT", "TOT"], ["AAPL", "MSFT"])])
def test_symbols_without_prices_are_named(app, monkeypatch, others, columns):
    monkeypatch.setattr(
        DataProvider, "get_market_data",
        staticmethod(lambda ticker, **kwargs: None if ticker == "TOT" else _history(ticker)),
    )
    for symbol in others:
        db.add_to_watchlist(WatchlistItem(symbol=symbol, name=symbol, asset_type="stock"))
    app.run()
    assert not app.exception
    tab = _correlation_tab(app)
    assert "TOT" in tab.warning[0].value and "MSFT" not in tab.warning[0].value
    if columns:
        assert list(tab.dataframe[0].value.columns) == columns
    else:
        assert "mindestens zwei Symbole" in tab.info[0].value


def test_new_indicators_are_selectable_and_drawn(app):
    app.run()
    for label in ("ROC (10)", "OBV", "VWAP"):
        next(c for c in app.checkbox if c.label == label).check()
    app.run()
    assert not app.exception
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert {"ROC (10)", "OBV", "VWAP"} <= {trace.get("name") for trace in spec["data"]}


def test_short_period_explains_instead_of_empty_matrix(app, monkeypatch):
    monkeypatch.setattr(
        DataProvider, "get_market_data",
        staticmethod(lambda ticker, **kwargs: _history(ticker).tail(20)),
    )
    db.add_to_watchlist(WatchlistItem(symbol="MSFT", name="MSFT", asset_type="stock"))
    app.run()
    tab = _correlation_tab(app)
    assert "längeren Zeitraum" in tab.info[0].value
    assert not tab.dataframe
