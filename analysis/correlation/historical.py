"""Descriptive historical correlation helpers for a watchlist.

The functions in this module deliberately operate on caller-provided price
snapshots.  They do not fetch market data, rank assets, create portfolio
weights, or emit trading advice.  The output is a neutral descriptive view of
pairwise return co-movement for a documented window.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


DISCLAIMER = (
    "Historische, deskriptive Korrelationssicht — keine Anlageberatung, "
    "keine Diversifikations- oder Handelsentscheidung."
)


@dataclass(frozen=True)
class CorrelationConfig:
    """Reproducible parameters for the historical matrix."""

    window: int = 252
    min_observations: int = 30
    method: str = "pearson"
    include_score: bool = True

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("window muss mindestens 2 sein")
        if self.min_observations < 2:
            raise ValueError("min_observations muss mindestens 2 sein")
        if self.method not in {"pearson", "spearman"}:
            raise ValueError("method muss 'pearson' oder 'spearman' sein")


@dataclass(frozen=True)
class CorrelationReport:
    """Matrix plus transparent metadata for a UI or an audit log."""

    matrix: pd.DataFrame
    pair_observations: pd.DataFrame
    config: CorrelationConfig
    diversification_score: float | None
    disclaimer: str = DISCLAIMER


def _coerce_prices(prices: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    """Return a numeric, chronologically ordered adjusted-close frame."""
    if isinstance(prices, pd.DataFrame):
        frame = prices.copy()
    elif isinstance(prices, Mapping):
        series = {}
        for symbol, values in prices.items():
            series[str(symbol)] = values if isinstance(values, pd.Series) else pd.Series(values)
        frame = pd.DataFrame(series)
    else:
        raise TypeError("prices muss ein DataFrame oder eine Symbol-zu-Serie-Zuordnung sein")

    if frame.empty:
        return pd.DataFrame()

    frame.columns = [str(column) for column in frame.columns]
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    if frame.index.has_duplicates:
        # A duplicate timestamp must not count twice in a pairwise window.
        frame = frame.groupby(level=0, sort=True).last()
    else:
        frame = frame.sort_index()
    return frame


def calculate_returns(
    prices: pd.DataFrame | Mapping[str, Any],
    *,
    window: int = 252,
) -> pd.DataFrame:
    """Calculate simple returns from adjusted-close snapshots.

    Missing values remain missing so the matrix can use pairwise-complete
    observations.  No forward fill is performed because it would invent a
    price and distort the historical relationship.
    """
    config = CorrelationConfig(window=window)
    frame = _coerce_prices(prices).tail(config.window)
    if frame.empty:
        return frame
    return frame.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def historical_correlation_matrix(
    prices: pd.DataFrame | Mapping[str, Any],
    *,
    config: CorrelationConfig | None = None,
) -> pd.DataFrame:
    """Build a pairwise-complete return-correlation matrix."""
    config = config or CorrelationConfig()
    returns = calculate_returns(prices, window=config.window)
    if returns.empty:
        return pd.DataFrame()

    matrix = returns.corr(method=config.method, min_periods=config.min_observations)
    # Keep symbols and ordering deterministic even when a column is all NaN.
    matrix = matrix.reindex(index=returns.columns, columns=returns.columns)
    return matrix


def pair_observation_counts(
    prices: pd.DataFrame | Mapping[str, Any],
    *,
    config: CorrelationConfig | None = None,
) -> pd.DataFrame:
    """Return the number of pairwise-complete return observations."""
    config = config or CorrelationConfig()
    returns = calculate_returns(prices, window=config.window)
    if returns.empty:
        return pd.DataFrame()
    present = returns.notna().astype(int)
    counts = present.T.dot(present)
    return counts.reindex(index=returns.columns, columns=returns.columns)


def diversification_score(matrix: pd.DataFrame) -> float | None:
    """Return an optional neutral compactness score in ``[0, 1]``.

    ``1`` means the finite off-diagonal correlations are close to zero and
    ``0`` means they are close to +/-1.  It is a display aid, not an asset
    ranking or a recommendation.  ``None`` is returned when no pair exists.
    """
    if matrix.empty or len(matrix.columns) < 2:
        return None
    values = matrix.to_numpy(dtype=float)
    off_diagonal = values[~np.eye(values.shape[0], dtype=bool)]
    finite = np.abs(off_diagonal[np.isfinite(off_diagonal)])
    if finite.size == 0:
        return None
    return float(np.clip(1.0 - finite.mean(), 0.0, 1.0))


def build_correlation_report(
    prices: pd.DataFrame | Mapping[str, Any],
    *,
    config: CorrelationConfig | None = None,
) -> CorrelationReport:
    """Build the matrix, observation counts, and optional neutral score."""
    config = config or CorrelationConfig()
    matrix = historical_correlation_matrix(prices, config=config)
    counts = pair_observation_counts(prices, config=config)
    score = diversification_score(matrix) if config.include_score else None
    return CorrelationReport(
        matrix=matrix,
        pair_observations=counts,
        config=config,
        diversification_score=score,
    )


__all__ = [
    "DISCLAIMER",
    "CorrelationConfig",
    "CorrelationReport",
    "build_correlation_report",
    "calculate_returns",
    "diversification_score",
    "historical_correlation_matrix",
    "pair_observation_counts",
]
