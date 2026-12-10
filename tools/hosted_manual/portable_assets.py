"""Validated, portable challenge datasets and cache bundles for private hosted runs."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import caches
import frozen_map
import geometry
import map_agent
import mapping
import numpy as np
import planner
from prepare_run import digest, verify_source

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "artifacts/manifest.json"


def profile(name):
    profiles = json.loads(MANIFEST.read_text())["profiles"]
    if name not in profiles:
        raise ValueError(f"Unsupported artifact profile: {name}")
    return profiles[name]


def asset_root():
    return (
        Path(os.environ.get("VIS_NAV_ASSET_ROOT", ROOT / "artifacts/cache")).expanduser().resolve()
    )


def data_root():
    return Path(os.environ.get("VIS_NAV_DATA_ROOT", ROOT / "data/datasets")).expanduser().resolve()


def verify_profile(name):
    spec = profile(name)
    verify_source(ROOT, "recovery")
    inventory_path = ROOT / "artifacts" / spec["input_inventory"]
    if digest(inventory_path) != spec["input_inventory_sha256"]:
        raise RuntimeError("Input inventory fingerprint mismatch")
    inventory = json.loads(inventory_path.read_text())
    if inventory["challenge_id"] != spec["challenge_id"] or inventory["counts"] != spec["counts"]:
        raise RuntimeError("Challenge or input inventory mismatch")
    raw = data_root() / spec["challenge_id"]
    assets = asset_root() / name
    floor_path = ROOT / "data/floor_mask.npz"
    if digest(floor_path) != spec["floor_mask_sha256"]:
        raise RuntimeError("Floor calibration fingerprint mismatch")
    expected_input = inventory["files"]
    expected_cache = spec["cache_sha256"]
    for base, expected in ((raw, expected_input), (assets, expected_cache)):
        if not base.is_dir() or base.is_symlink():
            raise RuntimeError(f"Missing or symlinked data directory: {base}")
        for name, sha in expected.items():
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError("Unsafe artifact manifest path")
            path = base / rel
            if any(p.is_symlink() for p in [path, *list(path.parents)[: len(rel.parts) - 1]]):
                raise RuntimeError(f"Symlinked input or cache: {name}")
            if not path.is_file() or digest(path) != sha:
                raise RuntimeError(f"Input or cache hash mismatch: {path}")
    floor = geometry.FloorMask.load(floor_path)
    with np.load(assets / "map_graph.npz") as z:
        frozen_map.validate_grid_cache(z, floor)
        camera = np.array([geometry.CAMERA[k] for k in frozen_map.CAMERA_KEYS])
        if (
            list(z["log_odds"].shape) != spec["grid_shape"]
            or int(z["routes"]) != 3
            or not np.array_equal(z["camera"], camera)
            or any(
                z[f"poses_{i}"].shape != (n, 3) or not np.isfinite(z[f"poses_{i}"]).all()
                for i, n in enumerate(spec["counts"])
            )
        ):
            raise RuntimeError("Map geometry, poses or camera mismatch")
        if spec["solver"] == "gtsam" and ("solver" not in z.files or str(z["solver"]) != "gtsam"):
            raise RuntimeError("GTSAM map solver provenance mismatch")
        if spec["solver"] == "scipy" and "solver" in z.files and str(z["solver"]) != "scipy":
            raise RuntimeError("SciPy map solver provenance mismatch")
    with np.load(assets / "links.npz") as z:
        if "fingerprint" not in z.files or str(z["fingerprint"]) != caches.fingerprint(
            caches.LINKS
        ):
            raise RuntimeError("Visual-link fingerprint mismatch")
    if json.loads((assets / "motion.json").read_text()).get("fingerprint") != caches.fingerprint(
        caches.MOTION, floor
    ):
        raise RuntimeError("Motion cache fingerprint mismatch")
    return spec, inventory, raw, assets


def create_run(name, label):
    print(f"Verifying {name} dataset, cache hashes and source...", flush=True)
    spec, inventory, raw, assets = verify_profile(name)
    inputs, cache = inventory["files"], spec["cache_sha256"]
    needed = sum((raw / n).stat().st_size for n in inputs) + sum(
        (assets / n).stat().st_size for n in cache
    )
    if shutil.disk_usage(ROOT).free < needed + 2 * 1024**3:
        raise RuntimeError("Insufficient disk space for independent run data")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = (
        ROOT
        / "results/41x41_hosted_development_runs/runs"
        / f"recovery_{label}_{stamp}_{uuid.uuid4().hex[:8]}"
    )
    data = run / "data"
    data.mkdir(parents=True, exist_ok=False)
    print("Copying and verifying independent run data...", flush=True)
    for base, files in ((raw, inputs), (assets, cache)):
        for rel, sha in files.items():
            src, dst = base / rel, data / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst, follow_symlinks=False)
            a, b = src.stat(), dst.stat()
            if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino) or digest(dst) != sha:
                raise RuntimeError(f"Private copy verification failed: {rel}")
    manifest = {
        "variant": "recovery",
        "map": spec["solver"],
        "challenge": "actual" if name.startswith("actual_") else "practice",
        "challenge_id": spec["challenge_id"],
        "artifact_profile": name,
        "label": label,
        "created_utc": stamp,
        "source_commit": verify_source(ROOT, "recovery"),
        "historical_commit": spec["historical_commit"],
        "private_data": str(data),
        "input_inventory_sha256": spec["input_inventory_sha256"],
        "cache_sha256": cache,
        "route_counts": spec["counts"],
        "worktree": str(ROOT),
    }
    (run / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run, data


def verify_links(graph, links, cache_path):
    if cache_path is None or not Path(cache_path).is_file():
        raise RuntimeError("Missing visual-link cache; rebuilding is prohibited")
    with np.load(cache_path) as z:
        if "fingerprint" not in z.files or str(z["fingerprint"]) != caches.fingerprint(
            caches.LINKS
        ):
            raise RuntimeError("Incompatible visual-link fingerprint")
        saved = {tuple(map(int, p)) for p in z["pairs"]}
    if not {(int(graph.row[a]), int(graph.row[b])) for a, b in links}.issubset(saved):
        raise RuntimeError("Incomplete visual links; rebuilding is prohibited")


def load_agent(data, name):
    spec = profile(name)
    original = planner.PlaceGraph._inliers

    def checked(graph, frozen, links, cache_path):
        verify_links(graph, links, cache_path)
        return original(graph, frozen, links, cache_path)

    def forbidden(*_a, **_kw):
        raise RuntimeError("Map rebuilding and recalibration are prohibited")

    print(f"Loading {name} map without rebuilding...", flush=True)
    with (
        mock.patch.dict(os.environ, {"VIS_NAV_OFFLINE_EXPERIMENT": "1"}),
        mock.patch.object(mapping, "build", forbidden),
        mock.patch.object(mapping, "calibrate", forbidden),
        mock.patch.object(planner.PlaceGraph, "_inliers", checked),
    ):
        agent = map_agent.MapAgent(data, solver=spec["solver"])
    if list(agent.store.grid.log_odds.shape) != spec["grid_shape"]:
        raise RuntimeError("Wrong map selected")
    if spec["solver"] == "gtsam":
        with np.load(ROOT / "artifacts/exports" / name / "place_graph.npz") as saved:
            if (
                not np.array_equal(agent.planner.pairs, saved["pairs"])
                or not np.allclose(agent.planner.poses, saved["poses"], rtol=0, atol=1e-9)
                or not np.allclose(agent.planner.weights, saved["weights"], rtol=0, atol=1e-9)
            ):
                raise RuntimeError("Planning graph differs from the recorded reconstruction")
    return agent
