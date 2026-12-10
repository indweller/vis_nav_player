"""Create a verified private run copy without writing to the reference dataset."""

import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import frozen_map
import geometry
import localiser
import map_agent

SNAPSHOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(os.environ.get("VIS_NAV_REFERENCE_ROOT", SNAPSHOT)).expanduser().resolve()
EXPECTED_HEAD = "18d0bc18a57fe432d87d2f221fcbdff814c6f884"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_source(root, variant):
    root = Path(root).resolve()
    if variant != "recovery" or root != SNAPSHOT:
        raise RuntimeError(f"Unexpected {variant} worktree: {root}")
    for module in (frozen_map, geometry, localiser, map_agent):
        if Path(module.__file__).resolve() != root / "source" / f"{module.__name__}.py":
            raise RuntimeError(f"Unexpected imported source module: {module.__name__}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", EXPECTED_HEAD, head], cwd=root, check=False
    ).returncode:
        raise RuntimeError("Checkpoint does not descend from the tested base")
    recorded = json.loads((root / "docs/recovery_c_source_manifest.json").read_text())
    if recorded["base_commit"] != EXPECTED_HEAD:
        raise RuntimeError("Unexpected source manifest base")
    expected_files = recorded["source_sha256"]
    for name, checksum in expected_files.items():
        if digest(root / name) != checksum:
            raise RuntimeError(f"Source differs from manifest: {name}")
    source_files = {str(p.relative_to(root)) for p in (root / "source").rglob("*.py")}
    if source_files != set(expected_files):
        raise RuntimeError("Snapshot source inventory differs from the tested experiment")
    for name, checksum in recorded["config_sha256"].items():
        if digest(root / name) != checksum:
            raise RuntimeError(f"Configuration differs from baseline: {name}")
    for package, expected in recorded["tested_packages"].items():
        if version(package) != expected:
            raise RuntimeError(f"Package differs from tested environment: {package}")
    return head


def create_run(root, variant, label="manual"):
    verify_source(root, variant)
    from portable_assets import create_run as create_private_run

    return create_private_run("practice_scipy", label)
