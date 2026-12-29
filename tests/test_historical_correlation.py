"""Deterministic synthetic checks for the historical watchlist view."""
import numpy as np
import pandas as pd
import pytest

from analysis.correlation import (
    CorrelationConfig,
    build_correlation_report,
    calculate_returns,
    historical_correlation_matrix,
)


def _prices():
    growth = np.linspace(1.01, 1.04, 80)
    base = pd.Series(
        100.0 * growth.cumprod(),
        index=pd.date_range("2026-01-01", periods=80),
    )
    return {
        "AAA": base,
        "BBB": base * 2.0,
        "CCC": 10000.0 / base,
        "SPARSE": base.mask(base.index.day % 5 == 0),
    }


def test_matrix_is_deterministic_and_neutral_for_synthetic_prices():
    matrix = historical_correlation_matrix(
        _prices(),
        config=CorrelationConfig(window=60, min_observations=30),
    )
    assert matrix.loc["AAA", "BBB"] == pytest.approx(1.0)
    assert matrix.loc["AAA", "CCC"] < -0.99
    assert matrix.loc["AAA", "AAA"] == pytest.approx(1.0)
    assert matrix.index.tolist() == ["AAA", "BBB", "CCC", "SPARSE"]


def test_pairwise_missing_data_and_window_are_explicit():
    config = CorrelationConfig(window=20, min_observations=18)
    report = build_correlation_report(_prices(), config=config)
    returns = calculate_returns(_prices(), window=20)
    assert len(returns) == 20
    assert report.pair_observations.loc["AAA", "SPARSE"] < 18
    assert np.isnan(report.matrix.loc["AAA", "SPARSE"])
    assert report.disclaimer.startswith("Historische, deskriptive")


def test_config_rejects_ambiguous_or_unbounded_parameters():
    with pytest.raises(ValueError):
        CorrelationConfig(window=1)
    with pytest.raises(ValueError):
        CorrelationConfig(method="kendall")
