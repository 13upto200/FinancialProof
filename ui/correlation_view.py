"""Neutral Streamlit view for a caller-provided historical matrix."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from analysis.correlation import CorrelationConfig, CorrelationReport, build_correlation_report


def render_correlation_view(
    prices: pd.DataFrame | Mapping[str, Any],
    *,
    config: CorrelationConfig | None = None,
) -> CorrelationReport:
    """Render a descriptive matrix without fetching data or ranking assets."""
    report = build_correlation_report(prices, config=config)
    st.subheader("Historische Korrelationsmatrix")
    st.caption(
        "Nur historische, paarweise vollständige Renditen. Die Darstellung "
        "ist keine Anlageberatung und keine Diversifikations- oder Handelsentscheidung."
    )

    if report.matrix.empty:
        st.info("Für die Korrelationssicht liegen keine verwertbaren Kurse vor.")
        return report

    st.dataframe(report.matrix.round(3), width="stretch")
    st.caption(
        f"Fenster: {report.config.window} Beobachtungen · "
        f"Mindestzahl je Paar: {report.config.min_observations} · "
        f"Methode: {report.config.method} · Fehlwerte: paarweise ausgelassen"
    )
    if report.diversification_score is not None:
        st.metric(
            "Deskriptiver Diversifikationshinweis",
            f"{report.diversification_score:.2f}",
            help="Nur Kompaktdarstellung der absoluten Off-Diagonal-Korrelationen; kein Ranking.",
        )
    return report


__all__ = ["render_correlation_view"]
