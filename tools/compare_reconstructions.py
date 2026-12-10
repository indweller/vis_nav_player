"""Compare completed offline reconstruction exports without modifying either input."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from geometry import OCCUPIED_LOG_ODDS  # noqa: E402


def describe(directory):
    summary_path = directory / "summary.json"
    preview = not summary_path.is_file()
    summary = json.loads((directory / ("manifest.json" if preview else "summary.json")).read_text())
    goal = json.loads((directory / "goal_pose.json").read_text())
    route = json.loads((directory / "planned_route.json").read_text())
    if goal is not None and "pose_xyyaw_rad" in goal:
        x, y, yaw = goal["pose_xyyaw_rad"]
        goal = {**goal, "x": x, "y": y, "yaw": yaw}
    components = None
    if (directory / "place_graph.npz").is_file():
        with np.load(directory / "place_graph.npz") as z:
            n, edges = len(z["poses"]), z["pairs"]
            adjacency = coo_matrix(
                (
                    np.ones(len(edges) * 2),
                    (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
                ),
                shape=(n, n),
            )
            components = int(connected_components(adjacency, directed=False, return_labels=False))
    waypoints = np.asarray(route["waypoints_xyyaw_rad"]) if route else np.empty((0, 3))
    length = (
        float(np.linalg.norm(np.diff(waypoints[:, :2], axis=0), axis=1).sum())
        if len(waypoints)
        else None
    )
    return {
        "solver": summary.get("solver", "unverified legacy preview"),
        "summary": summary,
        "goal": goal,
        "route_length_m": route.get("length_m", length) if route else None,
        "route_start_xyyaw_rad": waypoints[0].tolist() if len(waypoints) else None,
        "route_waypoints": len(route["waypoints_xyyaw_rad"]) if route else 0,
        "graph_components": components,
        "note": "Legacy preview uses its recorded goal and route; graph export is unavailable."
        if preview
        else None,
    }


def compare(a, b):
    report = {"a": {"path": str(a), **describe(a)}, "b": {"path": str(b), **describe(b)}}
    with np.load(a / "occupancy_grid.npz") as za, np.load(b / "occupancy_grid.npz") as zb:
        ra, rb = float(za["res"]), float(zb["res"])
        oa, ob = za["origin"], zb["origin"]
        grid_a = za["log_odds"] >= OCCUPIED_LOG_ODDS
        grid_b = zb["log_odds"] >= OCCUPIED_LOG_ODDS
        offset = (ob - oa) / ra
        if np.isclose(ra, rb) and np.allclose(offset, np.round(offset), atol=1e-7):
            dx, dy = np.round(offset).astype(int)
            x0, x1 = max(0, dx), min(grid_a.shape[1], dx + grid_b.shape[1])
            y0, y1 = max(0, dy), min(grid_a.shape[0], dy + grid_b.shape[0])
            if x0 < x1 and y0 < y1:
                aa = grid_a[y0:y1, x0:x1]
                bb = grid_b[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
                union = np.count_nonzero(aa | bb)
                report["grid_overlap"] = {
                    "cells": int(aa.size),
                    "a_occupied": int(aa.sum()),
                    "b_occupied": int(bb.sum()),
                    "intersection": int((aa & bb).sum()),
                    "union": int(union),
                    "occupied_iou": float((aa & bb).sum() / union) if union else None,
                }
        report.setdefault("grid_overlap", None)
    with (
        np.load(a / "exploration_trajectories.npz") as za,
        np.load(b / "exploration_trajectories.npz") as zb,
    ):
        if set(za.files) != set(zb.files):
            raise ValueError("Trajectory route sets differ")
        report["trajectory_disagreement"] = {}
        for key in sorted(za.files):
            pa, pb = za[key], zb[key]
            if pa.shape != pb.shape:
                raise ValueError(f"Frame counts differ for {key}")
            delta = np.linalg.norm(pa[:, :2] - pb[:, :2], axis=1)
            yaw = np.rad2deg(np.arctan2(np.sin(pa[:, 2] - pb[:, 2]), np.cos(pa[:, 2] - pb[:, 2])))
            report["trajectory_disagreement"][key] = {
                "frames": len(pa),
                "position_rms_m": float(np.sqrt(np.mean(delta**2))),
                "position_p95_m": float(np.percentile(delta, 95)),
                "yaw_rms_deg": float(np.sqrt(np.mean(yaw**2))),
            }
    ga, gb = report["a"]["goal"], report["b"]["goal"]
    if ga is not None and gb is not None:
        yaw_delta = ga["yaw"] - gb["yaw"]
        report["goal_disagreement"] = {
            "position_m": float(np.hypot(ga["x"] - gb["x"], ga["y"] - gb["y"])),
            "yaw_deg": float(np.rad2deg(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta)))),
        }
    report["interpretation"] = (
        "Same-frame estimates, not ground-truth accuracy; grid overlap covers shared bounds only "
        "and unmapped cells are unknown. Different goal estimates or starting poses limit "
        "route comparisons."
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=Path, required=True, help="first completed export directory")
    p.add_argument("--b", type=Path, required=True, help="second completed export directory")
    p.add_argument(
        "--output", type=Path, required=True, help="new report below this worktree results/"
    )
    args = p.parse_args()
    out = args.output.resolve()
    if (ROOT / "results").resolve() not in out.parents or out.exists():
        p.error("Output must be a new file under this worktree results/")
    report = compare(args.a.resolve(), args.b.resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
