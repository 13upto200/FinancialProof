"""
Tiefgehende Testsuite zur Absicherung von Indikatoren, Signalen, Strategieregeln,
Datenbank-Resilienz und Launcher-Umgebungen.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.database import AnalysisResult, DatabaseManager, Job, JobStatus, StrategyPreset
from core.strategy_manager import StrategyManager, StrategyRuleError
import financialproof_launcher
from indicators.signals import (
    Signal,
    SignalGenerator,
    SignalStrength,
    SignalType,
    format_signal_for_display,
)
from indicators.technical import INDICATOR_CONFIGS, IndicatorType, TechnicalIndicators
from translator import TranslationSystem


@pytest.fixture
def base_ohlcv() -> pd.DataFrame:
    n = 60
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    prices = 100.0 + np.linspace(0, 10, n)
    return pd.DataFrame(
        {
            "Open": prices - 0.5,
            "High": prices + 1.0,
            "Low": prices - 1.0,
            "Close": prices,
            "Volume": np.full(n, 1000.0),
        },
        index=dates,
    )


# ==========================================
# 1. TECHNICAL INDICATORS EXTENDED TESTS
# ==========================================

class TestTechnicalIndicatorsExtended:
    def test_indicator_configs_contains_all_types(self):
        expected_keys = {"sma_20", "sma_50", "sma_200", "ema_12", "ema_26", "rsi", "bollinger", "macd", "stochastic", "atr", "roc", "obv", "vwap"}
        for k in expected_keys:
            assert k in INDICATOR_CONFIGS
            cfg = INDICATOR_CONFIGS[k]
            assert isinstance(cfg.indicator_type, IndicatorType)

    def test_roc_calculation(self, base_ohlcv):
        roc = TechnicalIndicators.roc(base_ohlcv["Close"], period=10)
        assert len(roc) == len(base_ohlcv)
        assert pd.isna(roc.iloc[0])
        assert not pd.isna(roc.iloc[15])
        assert roc.iloc[15] > 0

    def test_obv_calculation(self, base_ohlcv):
        obv = TechnicalIndicators.obv(base_ohlcv["Close"], base_ohlcv["Volume"])
        assert len(obv) == len(base_ohlcv)
        assert obv.iloc[-1] > obv.iloc[0]

    def test_vwap_calculation(self, base_ohlcv):
        vwap = TechnicalIndicators.vwap(
            base_ohlcv["High"],
            base_ohlcv["Low"],
            base_ohlcv["Close"],
            base_ohlcv["Volume"],
        )
        assert len(vwap) == len(base_ohlcv)
        assert not vwap.isna().any()

    def test_vwap_zero_volume_resilience(self, base_ohlcv):
        zero_vol = pd.Series(0.0, index=base_ohlcv.index)
        vwap = TechnicalIndicators.vwap(
            base_ohlcv["High"],
            base_ohlcv["Low"],
            base_ohlcv["Close"],
            zero_vol,
        )
        assert len(vwap) == len(base_ohlcv)
        assert not vwap.isna().any()
        expected_typ = (base_ohlcv["High"] + base_ohlcv["Low"] + base_ohlcv["Close"]) / 3
        np.testing.assert_allclose(vwap.values, expected_typ.values)

    @pytest.mark.parametrize("missing", ["price", "volume"])
    def test_vwap_ignores_incomplete_rows(self, missing):
        price = pd.Series([10.0, 20.0, 11.0])
        volume = pd.Series([100.0, 50.0, 300.0])
        (price if missing == "price" else volume).iloc[1] = np.nan
        vwap = TechnicalIndicators.vwap(price, price, price, volume)
        np.testing.assert_allclose(vwap.values, [10.0, 10.0, 10.75])

    @pytest.mark.parametrize("closes", [[np.nan] * 20, [np.nan, 5.0]])
    def test_momentum_without_two_prices_has_no_rsi(self, closes):
        state, rsi = TechnicalIndicators.get_momentum_state(pd.DataFrame({"Close": closes}))
        assert state == "neutral"
        assert np.isnan(rsi)

    def test_stochastic_calculation(self, base_ohlcv):
        stoch = TechnicalIndicators.stochastic(
            base_ohlcv["High"],
            base_ohlcv["Low"],
            base_ohlcv["Close"],
            k_period=14,
            d_period=3,
        )
        assert "k" in stoch and "d" in stoch
        assert len(stoch["k"]) == len(base_ohlcv)
        valid_k = stoch["k"].dropna()
        assert (valid_k >= 0).all() and (valid_k <= 100.01).all()

    def test_calculate_all_with_all_registered_indicators(self, base_ohlcv):
        all_keys = list(INDICATOR_CONFIGS.keys())
        res = TechnicalIndicators.calculate_all(base_ohlcv, all_keys)
        assert "roc" in res.columns
        assert "obv" in res.columns
        assert "vwap" in res.columns
        assert "stoch_k" in res.columns
        assert "atr" in res.columns
        assert "macd" in res.columns

    def test_get_trend_direction_empty_and_nan(self):
        assert TechnicalIndicators.get_trend_direction(pd.Series(dtype=float)) == "neutral"
        assert TechnicalIndicators.get_trend_direction(None) == "neutral"
        assert TechnicalIndicators.get_trend_direction(pd.Series([np.nan, np.nan])) == "neutral"

    def test_get_trend_direction_bullish_and_bearish(self):
        bull_series = pd.Series([100.0] * 25 + [120.0])
        bear_series = pd.Series([100.0] * 25 + [80.0])
        neutral_series = pd.Series([100.0] * 26)
        assert TechnicalIndicators.get_trend_direction(bull_series, 20) == "bullish"
        assert TechnicalIndicators.get_trend_direction(bear_series, 20) == "bearish"
        assert TechnicalIndicators.get_trend_direction(neutral_series, 20) == "neutral"

    def test_get_volatility_state_empty_and_normal(self, base_ohlcv):
        assert TechnicalIndicators.get_volatility_state(pd.DataFrame()) == "normal"
        assert TechnicalIndicators.get_volatility_state(None) == "normal"
        state = TechnicalIndicators.get_volatility_state(base_ohlcv)
        assert state in ("high", "normal", "low")

    def test_get_momentum_state_empty_and_values(self, base_ohlcv):
        state, rsi_val = TechnicalIndicators.get_momentum_state(pd.DataFrame())
        assert state == "neutral"
        assert math.isnan(rsi_val)

        state_valid, val_valid = TechnicalIndicators.get_momentum_state(base_ohlcv)
        assert state_valid in ("overbought", "oversold", "neutral")
        assert 0.0 <= val_valid <= 100.0


# ==========================================
# 2. SIGNALS GENERATOR & FORMATTER TESTS
# ==========================================

class TestSignalsGeneratorAndFormatter:
    def test_get_signal_summary_timezone_handling(self):
        gen = SignalGenerator()
        # TZ aware dataframe
        dates = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")
        df = pd.DataFrame(
            {
                "Open": [10.0] * 10,
                "High": [12.0] * 10,
                "Low": [8.0] * 10,
                "Close": [11.0] * 10,
                "Volume": [1000] * 10,
            },
            index=dates,
        )
        # TZ naive signal
        gen.signals = [
            Signal(
                date=pd.Timestamp("2026-01-08"),
                signal_type=SignalType.BUY,
                strength=SignalStrength.STRONG,
                indicator="Test",
                description="Test",
                price=11.0,
                confidence=0.9,
            )
        ]
        with patch.object(gen, "generate_all_signals", return_value=gen.signals):
            summary = gen.get_signal_summary(df)
            assert summary["buy_count"] == 1

        gen.signals[0].date = pd.Timestamp("2026-01-02")  # älter als das 5-Tage-Fenster
        with patch.object(gen, "generate_all_signals", return_value=gen.signals):
            assert gen.get_signal_summary(df)["buy_count"] == 0

    def test_format_signal_none_price_and_confidence(self):
        sig = Signal(
            date=pd.Timestamp("2026-01-01"),
            signal_type=SignalType.HOLD,
            strength=SignalStrength.WEAK,
            indicator="RSI",
            description="Neutral State",
            price=None,  # None price
            confidence=None,  # None confidence
        )
        formatted = format_signal_for_display(sig)
        assert formatted["price"] == "–"
        assert formatted["confidence"] == "–"
        assert formatted["emoji"] == "🟡"
        assert formatted["type"] == "Neutral"
        assert formatted["date"] == "01.01.2026"

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), "kaputt"])
    def test_format_signal_never_invents_numbers(self, value):
        sig = Signal(
            date=pd.Timestamp("2026-01-01"),
            signal_type=SignalType.BUY,
            strength=SignalStrength.WEAK,
            indicator="RSI",
            description="Test",
            price=value,
            confidence=value,
        )
        formatted = format_signal_for_display(sig)
        assert formatted["price"] == "–"
        assert formatted["confidence"] == "–"

    def test_format_signal_invalid_string_date(self):
        sig = Signal(
            date="2026-08-17",
            signal_type=SignalType.BUY,
            strength=SignalStrength.MODERATE,
            indicator="SMA",
            description="Upward cross",
            price=42.5,
            confidence=0.85,
        )
        formatted = format_signal_for_display(sig)
        assert formatted["date"] == "2026-08-17"
        assert formatted["price"] == "42.50"
        assert formatted["confidence"] == "85%"

    def test_price_action_engulfing_detection(self):
        gen = SignalGenerator()
        dates = pd.date_range("2026-01-01", periods=4, freq="D")
        # Kerze 0: neutral, Kerze 1: bearish (Open 100, Close 90), Kerze 2: bullish engulfing (Open 85, Close 105), Kerze 3: normal
        df = pd.DataFrame(
            {
                "Open": [100.0, 100.0, 85.0, 100.0],
                "High": [105.0, 102.0, 110.0, 105.0],
                "Low": [95.0, 88.0, 82.0, 95.0],
                "Close": [100.0, 90.0, 105.0, 100.0],
                "Volume": [1000.0, 1000.0, 2000.0, 1000.0],
            },
            index=dates,
        )
        gen._price_action_signals(df)
        engulfing_signals = [s for s in gen.signals if s.indicator == "Kerzenmuster"]
        assert len(engulfing_signals) > 0
        assert engulfing_signals[0].signal_type == SignalType.BUY
        assert "Bullish Engulfing" in engulfing_signals[0].description


# ==========================================
# 3. DATABASE RESILIENCE TESTS
# ==========================================

class TestDatabaseResilience:
    def test_pending_jobs_are_returned_oldest_first(self, tmp_path):
        db_mgr = DatabaseManager(tmp_path / "jobs.db")
        ids = [
            db_mgr.create_job(Job(symbol=symbol, analysis_type="arima"))
            for symbol in ("AAA", "BBB", "CCC")
        ]
        assert [job.id for job in db_mgr.get_jobs(status=JobStatus.PENDING)] == ids

    def test_row_to_job_corrupt_json(self):
        db_mgr = DatabaseManager(":memory:")
        corrupt_row = {
            "id": 1,
            "symbol": "AAPL",
            "analysis_type": "full",
            "parameters": "{invalid json: 123",
            "status": "COMPLETED",
            "progress": 100,
            "created_at": "2026-01-01",
            "started_at": "2026-01-01",
            "completed_at": "2026-01-01",
            "error_message": None,
        }
        job = db_mgr._row_to_job(corrupt_row)
        assert job.id == 1
        assert job.parameters is None
        assert job.status == JobStatus.COMPLETED

    def test_row_to_job_unknown_status_is_not_shown_as_pending(self):
        db_mgr = DatabaseManager(":memory:")
        invalid_status_row = {
            "id": 2,
            "symbol": "MSFT",
            "analysis_type": "quick",
            "parameters": None,
            "status": "UNKNOWN_CUSTOM_STATUS",
            "progress": None,
            "created_at": "2026-01-01",
            "started_at": None,
            "completed_at": None,
            "error_message": None,
        }
        job = db_mgr._row_to_job(invalid_status_row)
        assert job.status == JobStatus.FAILED
        assert job.progress == 0

    def test_row_to_result_corrupt_data_and_signals(self):
        db_mgr = DatabaseManager(":memory:")
        corrupt_result_row = {
            "id": 10,
            "job_id": 1,
            "summary": None,
            "details": "Details text",
            "data": "{corrupt",
            "signals": "[corrupt",
            "confidence": 0.75,
            "created_at": "2026-01-01",
        }
        res = db_mgr._row_to_result(corrupt_result_row)
        assert res.id == 10
        assert res.summary == ""
        assert res.data is None
        assert res.signals is None
        assert res.confidence == 0.75


# ==========================================
# 4. STRATEGY MANAGER BOUNDS TESTS
# ==========================================

class TestStrategyManagerBounds:
    def test_bounded_float_valid(self):
        val = StrategyManager._bounded_float("42.5", minimum=0.0, maximum=100.0, field_name="test")
        assert val == 42.5

    def test_bounded_float_rejects_nan_and_inf(self):
        with pytest.raises(StrategyRuleError, match="Ungültiger Zahlenwert"):
            StrategyManager._bounded_float(float("nan"), minimum=0.0, maximum=100.0, field_name="test")

        with pytest.raises(StrategyRuleError, match="Ungültiger Zahlenwert"):
            StrategyManager._bounded_float(float("inf"), minimum=0.0, maximum=100.0, field_name="test")

    def test_bounded_float_bounds_enforcement(self):
        with pytest.raises(StrategyRuleError, match="muss mindestens 10"):
            StrategyManager._bounded_float(5.0, minimum=10.0, maximum=50.0, field_name="param")

        with pytest.raises(StrategyRuleError, match="darf höchstens 50"):
            StrategyManager._bounded_float(60.0, minimum=10.0, maximum=50.0, field_name="param")


# ==========================================
# 5. LAUNCHER ENVIRONMENT DETECTION TESTS
# ==========================================

class TestLauncherEnvironment:
    @pytest.fixture(autouse=True)
    def _ohne_benutzerprofil(self, monkeypatch):
        monkeypatch.delenv("LOCALAPPDATA", raising=False)

    def test_launcher_checks_local_venv(self, tmp_path):
        fake_venv_scripts = tmp_path / ".venv" / "Scripts"
        fake_venv_scripts.mkdir(parents=True)
        fake_python = fake_venv_scripts / "python.exe"
        fake_python.write_text("#!fake python", encoding="utf-8")

        with patch("financialproof_launcher._project_dir", return_value=tmp_path):
            cmd = financialproof_launcher._python_command()
            assert cmd is not None
            assert str(fake_python) in cmd[0]

    def test_launcher_fallback_when_no_venv(self, tmp_path):
        with patch("financialproof_launcher._project_dir", return_value=tmp_path):
            with patch("shutil.which", side_effect=lambda x: "/usr/bin/" + x if x == "python.exe" else None):
                cmd = financialproof_launcher._python_command()
                assert cmd == ["/usr/bin/python.exe"]


# ==========================================
# 6. TRANSLATION SYSTEM ROBUSTNESS TESTS
# ==========================================

class TestTranslationSystemRobustness:
    def test_translation_empty_and_none_key(self, tmp_path):
        tr = TranslationSystem(default_lang="de", app_dir=tmp_path)
        assert tr.t("") == ""
        assert tr.t(None) == "None"

    def test_translation_add_and_retrieve(self, tmp_path):
        tr = TranslationSystem(default_lang="de", app_dir=tmp_path)
        tr.add_translation("Schließen", "Schließen", "Close")
        assert tr.t("Schließen") == "Schließen"
        tr.set_language("en")
        assert tr.t("Schließen") == "Close"
        tr.set_language("de")
        assert tr.t("Schließen") == "Schließen"
