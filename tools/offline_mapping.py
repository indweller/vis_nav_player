"""Build and export one challenge map offline, keeping downloaded inputs unchanged."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.append(str(ROOT / "tools/recovery_checkpoint"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import map_agent  # noqa: E402
import mapping  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from goal import find_goal  # noqa: E402


class Progress:
    """Wall-clock stage reporting; heartbeat does not inspect or change the solver."""

    def __init__(self, heartbeat_s=30):
        self.started = time.perf_counter()
        self.heartbeat_s = heartbeat_s
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.stack = []
        self.solve_count = 0
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop.set()
        self.thread.join(timeout=1)

    def message(self, message):
        print(f"[elapsed {time.perf_counter() - self.started:.1f}s] {message}", flush=True)

    @contextlib.contextmanager
    def stage(self, name):
        begin = time.perf_counter()
        with self.lock:
            self.stack.append((name, begin))
        self.message(f"START {name}")
        try:
            yield
        except BaseException:
            self.message(f"FAILED {name} after {time.perf_counter() - begin:.1f}s")
            raise
        else:
            self.message(f"DONE {name} in {time.perf_counter() - begin:.1f}s")
        finally:
            with self.lock:
                self.stack.pop()

    def _heartbeat(self):
        while not self.stop.wait(self.heartbeat_s):
            with self.lock:
                current = self.stack[-1] if self.stack else None
            if current:
                self.message(
                    f"RUNNING {current[0]} ({time.perf_counter() - current[1]:.1f}s in stage)"
                )


def verbose_solver(solver, progress):
    """Enable SciPy's output only; pass every numerical parameter through unchanged."""

    def run(*args, **kwargs):
        progress.solve_count += 1
        solve = progress.solve_count
        if kwargs.get("verbose", 0) != 0:
            raise RuntimeError("Unexpected non-default solver verbosity")
        kwargs["verbose"] = 2
        with progress.stage(f"SciPy pose-graph least_squares solve {solve}"):
            progress.message("SciPy columns include iteration, function evaluations and cost")
            result = solver(*args, **kwargs)
            progress.message(
                f"SciPy solve {solve}: nfev={result.nfev} njev={result.njev} "
                f"cost={result.cost:.9g} status={result.status}"
            )
            return result

    return run


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info(solver):
    packages = ["numpy", "scipy", "vis-nav-sdk"] + (["gtsam"] if solver == "gtsam" else [])
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {package: importlib.metadata.version(package) for package in packages},
    }


def dataset_files(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Dataset must be a real directory")
    target = root / "target.jpg"
    image = cv2.imread(str(target))
    if target.is_symlink() or image is None or image.shape[1] % 4:
        raise ValueError("target.jpg must be readable and contain four equal-width views")
    dirs = sorted(root.glob("traj_*"), key=lambda p: int(p.name.split("_")[1]))
    if [p.name for p in dirs] != ["traj_0", "traj_1", "traj_2"]:
        raise ValueError("Expected exactly traj_0, traj_1 and traj_2")
    files = [Path("target.jpg")]
    counts = []
    for route in dirs:
        if route.is_symlink():
            raise ValueError("Symlinked input routes are not supported")
        meta = route / "data_info.json"
        if meta.is_symlink():
            raise ValueError("Symlinked metadata is not supported")
        records = json.loads(meta.read_text())
        if not isinstance(records, list) or not records:
            raise ValueError(f"Empty or invalid metadata: {meta}")
        names = []
        for record in records:
            name = record.get("image")
            if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Unsafe image name in {meta}")
            if not isinstance(record.get("action"), list):
                raise ValueError(f"Missing action list in {meta}")
            file = route / name
            if file.is_symlink() or not file.is_file():
                raise ValueError(f"Missing or symlinked frame: {file}")
            names.append(name)
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate frame references in {meta}")
        for index in (0, len(names) // 2, len(names) - 1):
            sample = cv2.imread(str(route / names[index]))
            if sample is None or sample.shape[:2] != (240, 320):
                raise ValueError(f"Unexpected camera frame in {route}")
        files.append(meta.relative_to(root))
        files.extend((route / name).relative_to(root) for name in names)
        counts.append(len(names))
    return files, counts


def prepare(root, work, files, counts, progress=None):
    data = work / "data"
    marker = work / "input_manifest.json"
    if not work.exists():
        needed = sum((root / file).stat().st_size for file in files)
        if (
            shutil.disk_usage(work.parent if work.parent.exists() else ROOT).free
            < needed + 3 * 1024**3
        ):
            raise RuntimeError("Insufficient free space for the private data and map caches")
        work.mkdir(parents=True, exist_ok=False)
        data.mkdir()
        hashes = {}
        for index, relative in enumerate(files, 1):
            src, dst = root / relative, data / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst, follow_symlinks=False)
            source_hash = digest(src)
            src_stat, dst_stat = src.stat(), dst.stat()
            if digest(dst) != source_hash or (src_stat.st_dev, src_stat.st_ino) == (
                dst_stat.st_dev,
                dst_stat.st_ino,
            ):
                raise RuntimeError(f"Private copy verification failed: {relative}")
            hashes[str(relative)] = source_hash
            if progress and (index % 2000 == 0 or index == len(files)):
                progress.message(f"Input files copied and hash-verified: {index}/{len(files)}")
        marker.write_text(
            json.dumps({"source": str(root), "counts": counts, "sha256": hashes}) + "\n"
        )
    else:
        if not marker.is_file() or not data.is_dir():
            raise RuntimeError("Workspace is incomplete; choose a new workspace, do not overwrite")
        saved = json.loads(marker.read_text())
        if (
            saved["source"] != str(root)
            or saved["counts"] != counts
            or set(saved["sha256"]) != {str(p) for p in files}
        ):
            raise RuntimeError("Workspace belongs to a different or changed dataset")
        for index, relative in enumerate(files, 1):
            expected = saved["sha256"][str(relative)]
            if digest(root / relative) != expected or digest(data / relative) != expected:
                raise RuntimeError(f"Dataset content differs from the workspace: {relative}")
            if progress and (index % 2000 == 0 or index == len(files)):
                progress.message(f"Input files hash-verified: {index}/{len(files)}")
    return data


def cache_files(data):
    return sorted([*data.glob("*.npz"), *data.glob("motion.json")])


def validate_caches(data, work, solver, source_fingerprint):
    files = cache_files(data)
    manifest = work / "cache_manifest.json"
    if not files:
        if manifest.exists() or (work / "pose_graph").exists():
            raise RuntimeError("Incomplete prior build; choose a fresh workspace")
        return False
    if not (data / "map_graph.npz").is_file() or not manifest.is_file():
        raise RuntimeError("Incomplete or unverified caches; choose a fresh workspace")
    record = json.loads(manifest.read_text())
    if record.get("solver") != solver or record.get("source_fingerprint") != source_fingerprint:
        raise RuntimeError("Cache solver or source provenance mismatch or unverified")
    expected = record.get("files", {})
    if set(expected) != {p.name for p in files}:
        raise RuntimeError("Cache inventory changed; refusing to reuse")
    for file in files:
        if digest(file) != expected[file.name]:
            raise RuntimeError(f"Cache hash mismatch: {file}")
    return True


def save_graph(result, work):
    out = work / "pose_graph"
    out.mkdir(exist_ok=False)
    arrays = {f"optimized_nodes_{i}": p for i, p in enumerate(result.variants["graph"].poses)}
    arrays.update({f"dead_reckoned_{i}": p for i, p in enumerate(result.dead_reckoned)})
    np.savez_compressed(out / "poses.npz", **arrays)
    info = {
        "node_every": mapping.NODE_EVERY,
        "loop_candidates": result.candidates,
        "closures": [c.__dict__ for c in result.closures],
        "timings_s": result.seconds,
        "odometry_counts": result.counts,
    }
    (out / "constraints.json").write_text(json.dumps(info, default=clean, indent=2) + "\n")


def clean(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def export(agent, found, ranking, path, out, reused, timings, solver):
    grid = agent.store.grid
    origin, res, occupancy = grid.origin, grid.res, grid.occupied()
    extent = [
        origin[0],
        origin[0] + occupancy.shape[1] * res,
        origin[1],
        origin[1] + occupancy.shape[0] * res,
    ]
    np.savez_compressed(out / "occupancy_grid.npz", log_odds=grid.log_odds, origin=origin, res=res)
    np.savez_compressed(
        out / "exploration_trajectories.npz",
        **{f"route_{i}": p for i, p in enumerate(agent.store.poses)},
    )
    graph = agent.planner
    np.savez_compressed(
        out / "place_graph.npz",
        poses=graph.poses,
        pairs=graph.pairs,
        weights=graph.weights,
        route=graph.route,
        frame=graph.frame,
        consecutive=graph.consecutive,
        verified_links=graph.links,
    )
    goal = None if found is None else found._asdict()
    (out / "goal_pose.json").write_text(json.dumps(goal, default=clean, indent=2) + "\n")
    (out / "goal_candidates.json").write_text(
        json.dumps([c._asdict() for c in ranking], default=clean, indent=2) + "\n"
    )
    route = (
        None
        if path is None
        else {
            "start_xyyaw_rad": [0.0, 0.0, 0.0],
            "goal_xyyaw_rad": [found.x, found.y, found.yaw],
            "waypoints_xyyaw_rad": path.waypoints.tolist(),
            "graph_node_ids": list(path.nodes),
            "length_m": path.length,
        }
    )
    (out / "planned_route.json").write_text(json.dumps(route, default=clean, indent=2) + "\n")
    for kind, filename in (
        ("occupancy", "occupancy_map.png"),
        ("trajectories", "exploration_trajectories.png"),
        ("route", "map_with_route.png"),
    ):
        fig, ax = plt.subplots(figsize=(10, 10), layout="constrained")
        ax.imshow(occupancy, origin="lower", extent=extent, cmap="Greys", interpolation="nearest")
        if kind != "occupancy":
            for i, poses in enumerate(agent.store.poses):
                ax.plot(poses[:, 0], poses[:, 1], lw=0.6, alpha=0.6, label=f"exploration {i}")
            ax.scatter(
                0, 0, c="limegreen", edgecolors="black", s=45, label="initial pose", zorder=5
            )
            ax.arrow(0, 0, 0.25, 0, color="limegreen", width=0.02, zorder=5)
        if kind == "route" and found is not None:
            ax.scatter(
                found.x,
                found.y,
                c="gold",
                edgecolors="black",
                s=60,
                label="estimated goal",
                zorder=5,
            )
            ax.arrow(
                found.x,
                found.y,
                0.25 * math.cos(found.yaw),
                0.25 * math.sin(found.yaw),
                color="gold",
                width=0.02,
            )
            if path is not None:
                ax.plot(
                    path.waypoints[:, 0],
                    path.waypoints[:, 1],
                    c="magenta",
                    lw=2,
                    label="planned route",
                )
        if kind != "occupancy":
            ax.legend(loc="upper right", fontsize=8)
        ax.set(
            xlabel="map x (m)",
            ylabel="map y (m)",
            title="Estimated map: wall hits; unmarked cells are unknown",
        )
        ax.set_aspect("equal")
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)
    summary = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "historical_recovery_checkpoint": "32dd7b3b409f62e59e8479fdd44d2a5c178c7036",
        "solver": solver,
        "environment": environment_info(solver),
        "cache_reused": reused,
        "initial_pose_xyyaw_rad": [0, 0, 0],
        "frame_counts": [len(r.frames) for r in agent.routes],
        "grid_shape": list(occupancy.shape),
        "grid_origin": list(origin),
        "resolution_m": res,
        "graph_nodes": graph.n,
        "graph_edges": len(graph.pairs),
        "goal_found": found is not None,
        "route_found": path is not None,
        "timings_s": timings,
        "note": "Hit-only occupancy: unmarked cells are unknown, not confirmed free.",
    }
    (out / "summary.json").write_text(json.dumps(summary, default=clean, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="original downloaded dataset")
    parser.add_argument("--solver", choices=("scipy", "gtsam"), default="scipy")
    parser.add_argument("--workspace", type=Path, required=True, help="private copy and caches")
    parser.add_argument(
        "--output", type=Path, required=True, help="new output directory within workspace"
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="inspect inputs; build and write nothing"
    )
    args = parser.parse_args(argv)
    with Progress() as progress:
        return run(args, progress)


def run(args, progress):
    with progress.stage("source and environment verification"):
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        sys.path.insert(0, str(ROOT / "tools/recovery_checkpoint"))
        from prepare_run import verify_source

        verify_source(ROOT, "recovery")
        progress.message(f"Source revision: {revision}")
        if args.solver == "gtsam":
            try:
                import gtsam  # noqa: F401
            except ImportError as error:
                raise SystemExit("GTSAM unavailable: uv sync --locked --extra gtsam") from error
        source_files = sorted((ROOT / "source").glob("*.py")) + [
            ROOT / "data/floor_mask.npz",
            ROOT / "pyproject.toml",
            ROOT / "uv.lock",
            Path(__file__),
        ]
        source_fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "files": {str(p.relative_to(ROOT)): digest(p) for p in source_files},
                    "environment": environment_info(args.solver),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        progress.message(f"Solver: {args.solver}; source fingerprint: {source_fingerprint}")
    root, work, out = args.data.resolve(), args.workspace.resolve(), args.output.resolve()
    if (ROOT / "results").resolve() not in work.parents:
        raise SystemExit("Workspace must be a new directory under this worktree's results/")
    if root == work or root in work.parents or work in root.parents:
        raise SystemExit("Dataset and workspace must be separate directories")
    if work not in out.parents or (work / "data") in out.parents:
        raise SystemExit("Output must be inside the workspace and outside its data directory")
    with progress.stage("validate downloaded data and camera samples"):
        files, counts = dataset_files(root)
    progress.message(f"Frames per route: {counts}; total input files: {len(files)}")
    if args.validate_only:
        print(
            json.dumps(
                {
                    "dataset": str(root),
                    "route_counts": counts,
                    "files": len(files),
                    "workspace": str(work),
                    "output": str(out),
                    "network_calls": 0,
                },
                indent=2,
            )
        )
        return
    if out.exists():
        raise SystemExit(f"Output exists; choose a new output directory: {out}")
    with progress.stage("copy or verify private input data"):
        data = prepare(root, work, files, counts, progress)
    with progress.stage("verify existing map and planning caches"):
        reused = validate_caches(data, work, args.solver, source_fingerprint)
    progress.message(
        f"Map cache {'will be reused' if reused else 'does not exist; full build required'}"
    )
    if not reused and (work / "pose_graph").exists():
        raise RuntimeError("Incomplete pose-graph evidence; choose a fresh workspace")
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    original = mapping.build
    original_timer = mapping.Timer.stage
    original_freeze = map_agent.frozen_map.freeze
    original_motion = map_agent.load_motion
    original_graph = map_agent.planner_module.PlaceGraph.__init__

    @contextlib.contextmanager
    def logged_timer(timer, name):
        with progress.stage(f"mapping: {name}"), original_timer(timer, name):
            yield

    def logged_freeze(*a, **kw):
        with progress.stage("map freeze and frame-level VLAD descriptors"):
            return original_freeze(*a, **kw)

    def logged_motion(*a, **kw):
        with progress.stage("motion calibration or cache loading"):
            return original_motion(*a, **kw)

    def logged_graph(graph, *a, **kw):
        with progress.stage("place graph and visual-link cache"):
            return original_graph(graph, *a, **kw)

    def captured(*a, **kw):
        with progress.stage("mapping build"):
            result = original(*a, **kw)
        with progress.stage("save pose-graph evidence"):
            save_graph(result, work)
        progress.message("Continuing with frame-level VLAD descriptors and frozen-map creation")
        return result

    with (
        patch.dict(os.environ, {"VIS_NAV_OFFLINE_EXPERIMENT": "1"}),
        patch.object(mapping, "build", side_effect=captured),
        patch.object(mapping.Timer, "stage", logged_timer),
        patch.object(mapping, "least_squares", verbose_solver(mapping.least_squares, progress)),
        patch.object(map_agent.frozen_map, "freeze", logged_freeze),
        patch.object(map_agent, "load_motion", logged_motion),
        patch.object(map_agent.planner_module.PlaceGraph, "__init__", logged_graph),
        progress.stage("build or load frozen map and place graph"),
    ):
        agent = map_agent.MapAgent(data, solver=args.solver)
    ranking = []
    t = time.perf_counter()
    with progress.stage("localize goal from four photographs"):
        found = find_goal(
            map_agent.goal_views(data),
            agent.store,
            agent.camera,
            agent.floor,
            ranking=ranking,
            photographed=True,
        )
    goal_seconds = time.perf_counter() - t
    t = time.perf_counter()
    with progress.stage("compute Dijkstra route"):
        path = (
            None
            if found is None
            else agent.planner.plan((0.0, 0.0, 0.0), (found.x, found.y, found.yaw))
        )
    plan_seconds = time.perf_counter() - t
    with progress.stage("save visual and geometry caches"):
        agent.store.sift.flush()
    timings = {
        **agent.timings,
        "goal_localization": goal_seconds,
        "planning": plan_seconds,
        "total": time.perf_counter() - started,
    }
    with progress.stage("export map, trajectories, goal, route and figures"):
        export(agent, found, ranking, path, out, reused, timings, args.solver)
    with progress.stage("hash and record generated caches"):
        (work / "cache_manifest.json").write_text(
            json.dumps(
                {
                    "solver": args.solver,
                    "source_fingerprint": source_fingerprint,
                    "files": {p.name: digest(p) for p in cache_files(data)},
                },
                indent=2,
            )
            + "\n"
        )
    print(
        f"Output: {out}\nCaches: {data}\nCached map reused: {reused}\n"
        f"Goal found: {found is not None}; route found: {path is not None}",
        flush=True,
    )
    if found is None or path is None:
        raise SystemExit("No goal or connected route was found; inspect the saved outputs.")


if __name__ == "__main__":
    main()
