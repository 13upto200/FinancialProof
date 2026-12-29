"""Small UI integration guard for the neutral correlation view."""
import sys
import types

import numpy as np
import pandas as pd


class _FakeStreamlit:
    def __init__(self):
        self.subheaders = []
        self.captions = []
        self.frames = []
        self.metrics = []
        self.infos = []

    def subheader(self, text):
        self.subheaders.append(text)

    def caption(self, text):
        self.captions.append(text)

    def dataframe(self, frame, **kwargs):
        self.frames.append((frame, kwargs))

    def metric(self, label, value, **kwargs):
        self.metrics.append((label, value, kwargs))

    def info(self, text):
        self.infos.append(text)


def test_render_correlation_view_is_descriptive_and_uses_contract(monkeypatch):
    fake = _FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    sys.modules.pop("ui.correlation_view", None)
    from ui.correlation_view import render_correlation_view

    index = pd.date_range("2026-01-01", periods=40)
    base = pd.Series(np.arange(40.0) + 100, index=index)
    prices = {
        "AAA": base,
        "BBB": base * 2,
    }
    report = render_correlation_view(prices)

    assert report.matrix.loc["AAA", "BBB"] == 1.0
    assert fake.frames
    assert "keine Anlageberatung" in fake.captions[0]
    assert fake.metrics[0][0] == "Deskriptiver Diversifikationshinweis"
