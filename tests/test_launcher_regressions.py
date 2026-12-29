"""Regression tests for the local Windows launcher."""
from __future__ import annotations

import subprocess
from unittest import mock

import financialproof_launcher as launcher


def test_streamlit_available_returns_false_on_import_timeout():
    """A hanging Streamlit import check must not crash the launcher."""
    with mock.patch(
        "financialproof_launcher.subprocess.run",
        side_effect=subprocess.TimeoutExpired(["python", "-c", "import streamlit"], 10),
    ):
        assert launcher._streamlit_available(["python"]) is False


def test_python_command_prefers_local_profile_venv(tmp_path, monkeypatch):
    """START.bat creates the environment in LOCALAPPDATA, the launcher must find it first."""
    name = "pythonw.exe"
    local = tmp_path / "local" / "FinancialProof" / "venv" / "Scripts" / name
    project = tmp_path / "project" / "venv" / "Scripts" / name
    for exe in (local, project):
        exe.parent.mkdir(parents=True)
        exe.touch()
    monkeypatch.setattr(launcher, "_project_dir", lambda: tmp_path / "project")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert launcher._python_command() == [str(local)]
    monkeypatch.delenv("LOCALAPPDATA")
    assert launcher._python_command() == [str(project)]
