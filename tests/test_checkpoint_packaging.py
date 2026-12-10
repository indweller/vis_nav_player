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
    monkeypatch.syspath_prepend(str(prepare_run.SNAPSHOT / "tools/hosted_manual"))
    import portable_assets

    monkeypatch.setenv("VIS_NAV_DATA_ROOT", str(tmp_path / "missing_data"))
    monkeypatch.setenv("VIS_NAV_ASSET_ROOT", str(tmp_path / "missing_assets"))
    monkeypatch.setattr(prepare_run, "verify_source", lambda *_: "verified")
    monkeypatch.setattr(portable_assets, "verify_source", lambda *_: "verified")
    with pytest.raises(RuntimeError, match="Missing or symlinked"):
        prepare_run.create_run(prepare_run.SNAPSHOT, "recovery")
    assert not list(tmp_path.iterdir())


def test_source_verification_rejects_unexpected_worktree(prepare_run, tmp_path):
    with pytest.raises(RuntimeError, match="Unexpected"):
        prepare_run.verify_source(tmp_path, "recovery")
