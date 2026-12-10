"""Offline checks for the portable Recovery C checkpoint's fail-closed packaging."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def prepare_run(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools/recovery_checkpoint"
    monkeypatch.syspath_prepend(str(tools))
    return importlib.import_module("prepare_run")


def test_missing_external_asset_roots_refuse_before_any_copy(prepare_run, monkeypatch, tmp_path):
    monkeypatch.delenv("VIS_NAV_REFERENCE_ROOT", raising=False)
    monkeypatch.delenv("VIS_NAV_BASELINE_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="VIS_NAV_REFERENCE_ROOT and VIS_NAV_BASELINE_ROOT"):
        prepare_run.create_run(tmp_path, "recovery")
    assert not list(tmp_path.iterdir())


def test_source_verification_rejects_unexpected_worktree(prepare_run, tmp_path):
    with pytest.raises(RuntimeError, match="Unexpected"):
        prepare_run.verify_source(tmp_path, "recovery")
