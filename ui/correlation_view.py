"""Neutral Streamlit view for a caller-provided historical matrix."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from analysis.correlation import CorrelationConfig, CorrelationReport, build_correlation_report
from core.data_provider import DataProvider
from core.database import db
from translator import TranslationSystem

tr = TranslationSystem()


def render_watchlist_correlation(symbol: str, data: pd.DataFrame, period: str) -> None:
    """Korrelationssicht über das gewählte Symbol und die Watchlist."""
    prices = {symbol: data["Close"]}
    without_prices = []
    for item in db.get_watchlist():
        if item.symbol not in prices:
            history = DataProvider.get_market_data(item.symbol, period=period)
            if history is not None and not history.empty:
                prices[item.symbol] = history["Close"]
            else:
                without_prices.append(item.symbol)

    if without_prices:
        st.warning(tr.t("analysis.correlation.without_prices").format(symbols=", ".join(without_prices)))
    if len(prices) < 2:
        st.info(tr.t("analysis.correlation.need_two"))
        return
    render_correlation_view(prices)


def render_correlation_view(
    prices: pd.DataFrame | Mapping[str, Any],
    *,
    config: CorrelationConfig | None = None,
) -> CorrelationReport:
    """Render a descriptive matrix without fetching data or ranking assets."""
    report = build_correlation_report(prices, config=config)
    st.subheader(tr.t("analysis.correlation.title"))
    st.caption(tr.t("analysis.correlation.disclaimer"))

    if report.matrix.empty:
        st.info(tr.t("analysis.correlation.no_data"))
        return report

    counts = report.pair_observations.to_numpy()
    pairs = [counts[i, j] for i in range(len(counts)) for j in range(i + 1, len(counts))]
    if pairs and max(pairs) < report.config.min_observations:
        st.info(tr.t("analysis.correlation.too_short").format(minimum=report.config.min_observations))
        return report

    st.dataframe(report.matrix.round(3), width="stretch")
    st.caption(
        tr.t("analysis.correlation.parameters").format(
            lowest=min(pairs, default=0),
            highest=max(pairs, default=0),
            window=report.config.window,
            minimum=report.config.min_observations,
            method=report.config.method,
        )
    )
    if report.diversification_score is not None:
        st.metric(
            tr.t("analysis.correlation.score"),
            f"{report.diversification_score:.2f}",
            help=tr.t("analysis.correlation.score_help"),
        )
    return report


__all__ = ["render_correlation_view", "render_watchlist_correlation"]
