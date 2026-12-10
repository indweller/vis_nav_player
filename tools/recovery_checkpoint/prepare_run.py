"""Create a verified private run copy without writing to the reference dataset."""

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import frozen_map
import geometry
import localiser
import map_agent
import numpy as np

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
    root = Path(root).resolve()
    if not os.environ.get("VIS_NAV_REFERENCE_ROOT") or not os.environ.get("VIS_NAV_BASELINE_ROOT"):
        raise RuntimeError(
            "Set VIS_NAV_REFERENCE_ROOT and VIS_NAV_BASELINE_ROOT to the supplied local assets"
        )
    head = verify_source(root, variant)
    source = REFERENCE / "data/fa948e96c322"
    inventory = REFERENCE / "results/41x41_geometry_improvements/dataset_sha256.tsv"
    geom = json.loads(
        (REFERENCE / "results/41x41_geometry_improvements/execution_manifest.json").read_text()
    )
    baseline = Path(os.environ["VIS_NAV_BASELINE_ROOT"]).expanduser().resolve()
    prior = json.loads((baseline / "results/41x41_execution/completion_manifest.json").read_text())
    floor = geometry.FloorMask.load(root / "data/floor_mask.npz")
    with np.load(source / "map_graph.npz") as z:
        frozen_map.validate_grid_cache(z, floor)
        if z["log_odds"].shape != (318, 318):
            raise RuntimeError("Adaptive grid dimensions differ")
        route_counts = [len(z[f"poses_{i}"]) for i in range(int(z["routes"]))]
        if route_counts != [6943, 8318, 11832]:
            raise RuntimeError("Unexpected route counts")
    expected_cache = {k: v["sha256"] for k, v in prior["application_caches"].items()}
    expected_cache["map_graph.npz"] = geom["artifacts"]["C/map_graph.npz"]["sha256"]
    for name, sha in expected_cache.items():
        if digest(source / name) != sha:
            raise RuntimeError(f"Reference cache mismatch: {name}")
    baseline_preflight = json.loads(
        (baseline / "results/41x41_execution/preflight_manifest.json").read_text()
    )
    if digest(root / "data/floor_mask.npz") != baseline_preflight["floor_mask_sha256"]:
        raise RuntimeError("Floor mask differs from Variant C")
    total = 0
    for current, dirs, files in os.walk(source, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(current) / name
            if path.is_symlink():
                raise RuntimeError(f"Dataset symlink not allowed: {path}")
        for name in files:
            total += (Path(current) / name).stat().st_size
    free = shutil.disk_usage(root).free
    if free < total + 2 * 1024**3:
        raise RuntimeError("Insufficient space for private data and logs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = (
        root
        / "results/41x41_hosted_development_runs/runs"
        / f"{variant}_{label}_{stamp}_{uuid.uuid4().hex[:8]}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    destination = directory / "data"
    shutil.copytree(source, destination, copy_function=shutil.copy2, symlinks=False)
    count = 0
    for line in inventory.read_text().splitlines():
        expected, relative = line.split("\t", 1)
        original = source / relative
        copied = destination / relative
        if digest(copied) != expected:
            raise RuntimeError(f"Dataset hash mismatch: {relative}")
        a, b = original.stat(), copied.stat()
        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            raise RuntimeError(f"Hard-linked data: {relative}")
        count += 1
    if count != 27097:
        raise RuntimeError(f"Unexpected dataset inventory count: {count}")
    for name, sha in expected_cache.items():
        a, b = (source / name).stat(), (destination / name).stat()
        if digest(destination / name) != sha or (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            raise RuntimeError(f"Private cache invalid: {name}")
    manifest = {
        "variant": variant,
        "label": label,
        "created_utc": stamp,
        "source_commit": head,
        "source_sha256": {
            str(path.relative_to(root)): digest(path)
            for path in sorted((root / "source").rglob("*.py"))
        },
        "package_versions": {
            name: version(name)
            for name in ("vis-nav-sdk", "vis-nav-sim", "numpy", "opencv-python-headless")
        },
        "worktree": str(root),
        "challenge_id": "fa948e96c322",
        "route_counts": route_counts,
        "input_files_verified": count,
        "cache_sha256": expected_cache,
        "geometry_manifest_sha256": digest(
            REFERENCE / "results/41x41_geometry_improvements/execution_manifest.json"
        ),
        "dataset_inventory_sha256": digest(inventory),
        "private_data": str(destination),
    }
    (directory / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return directory, destination
