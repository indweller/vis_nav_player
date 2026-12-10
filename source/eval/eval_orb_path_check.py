"""
Does an ORB-SLAM3 atlas agree with the map agent where a route to the goal runs?

    uv run source/eval/eval_orb_path_check.py --data data/8869523a7415 --suffix _c1 _c2 _c6

no scale (RGB-D is metric), on the keyframes within PATH_M of the path, SPOT_M of the spawn or of
the goal. Two paths, two tables (nothing is rebuilt):
goal. Two paths, two tables (nothing is rebuilt):
  map agent  the path of ``MapAgent.planner.plan`` from the spawn (0, 0, 0) to the map agent's goal
             (``find_goal``), selected on the keyframes' map agent positions;
  ORB agent  the path of ``OrbMapAgent.planner.plan`` (orb_map_agent.py) on the atlas from its
             spawn to the ORB goal (orbslam_nav.goal.find_goal), selected on the keyframes' ORB
             positions.
Per row: the residual (m) of the keyframes within PATH_M of the path (they are in the fit):
median, p90, max; the residual at the spawn (the distance from the aligned ORB spawn frame's origin
to the map agent's spawn); the distance from the ORB goal in the map agent's frame to the map
agent's goal. Pass: path p90 < PASS_PATH_M and goal distance < PASS_GOAL_M.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from map_agent import Config, MapAgent, find_goal, goal_views
from orbslam_nav import goal as orb_goal
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.frames import Spawn, origin
from orbslam_nav.orb_map_agent import OrbMapAgent
from scipy.spatial import cKDTree

PATH_M = 0.3
SPOT_M = 0.5
PASS_PATH_M, PASS_GOAL_M = 0.2, 0.15
STEP_M = 0.02
"""Spacing of the points the path is sampled at."""


def se2(z: np.ndarray, w: np.ndarray) -> tuple[complex, complex]:
    """``r, t`` (|r| = 1) minimising |r z + t - w|^2: a rotation and a translation, no scale."""
    zc, wc = z.mean(), w.mean()
    r = (np.conj(z - zc) * (w - wc)).sum()
    r /= abs(r)
    return r, wc - r * zc


def dense(waypoints: np.ndarray) -> np.ndarray:
    out = [
        a + (b - a) * np.linspace(0, 1, max(2, int(np.ceil(np.hypot(*(b - a)) / STEP_M))))[:, None]
        for a, b in zip(waypoints[:-1], waypoints[1:], strict=True)
    ]
    return np.vstack(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/8869523a7415"))
    p.add_argument("--suffix", nargs="+", default=["_c1", "_c2", "_c6"])
    args = p.parse_args()
    data = args.data

    agent = MapAgent(data, config=Config())
    views = goal_views(data)
    found = find_goal(views, agent.store, agent.camera, agent.floor, photographed=True)
    if found is None:
        raise SystemExit("the map agent finds no goal")
    goal = (found.x, found.y, found.yaw)
    path = agent.planner.plan((0.0, 0.0, 0.0), goal)
    if path is None:
        raise SystemExit("no path from the spawn to the goal")
    line = dense(path.waypoints[:, :2])
    print(
        f"map agent goal ({goal[0]:.3f}, {goal[1]:.3f}); path {path.length:.2f} m, "
        f"{len(path.nodes)} nodes"
    )
    agent_goal = complex(goal[0], goal[1])
    rows: dict[str, list[str]] = {"map agent": [], "ORB agent": []}
    for suffix in args.suffix:
        os.environ["ORB_CACHE_SUFFIX"] = suffix
        with np.load(map_path(data)) as saved:
            kf_map, kf_time, kf_tcw, lengths = (
                saved[k] for k in ("kf_map", "kf_time", "kf_tcw", "lengths")
            )
        with np.load(data / "map_graph.npz") as graph:
            poses = [graph[f"poses_{k}"] for k in range(len(lengths))]
        route, frame = frame_of(kf_time, lengths)
        keep = np.where(kf_map == kf_map[int(np.argmin(kf_time))])[0]
        planar = Spawn(origin(kf_time, kf_tcw)).poses(kf_tcw)[keep]
        z = planar[:, 0] + 1j * planar[:, 1]
        target = np.array([poses[r][i][:2] for r, i in zip(route[keep], frame[keep], strict=True)])
        w = target[:, 0] + 1j * target[:, 1]
        orb = orb_goal.find_goal(data, views)
        if orb is None:
            for table in rows.values():
                table.append(f"{suffix:<6} ORB finds no goal")
            continue
        orb_xy = complex(orb.x, orb.y)
        orb_path = OrbMapAgent(data).planner.plan((0.0, 0.0, 0.0), (orb.x, orb.y, orb.yaw))
        if orb_path is None:
            rows["ORB agent"].append(f"{suffix:<6} no ORB path")
        for name, seen, line, end in (
            ("map agent", w, dense(path.waypoints[:, :2]), agent_goal),
            (
                "ORB agent",
                z,
                None if orb_path is None else dense(orb_path.waypoints[:, :2]),
                orb_xy,
            ),
        ):
            if line is None:
                continue
            xy = np.column_stack([seen.real, seen.imag])
            on_path = cKDTree(line).query(xy)[0] <= PATH_M
            used = on_path | (np.abs(seen) <= SPOT_M) | (np.abs(seen - end) <= SPOT_M)
            r, t = se2(z[used], w[used])
            res = np.abs(r * z[on_path] + t - w[on_path])
            gap = abs(r * orb_xy + t - agent_goal)
            ok = np.percentile(res, 90) < PASS_PATH_M and gap < PASS_GOAL_M
            rows[name].append(
                f"{suffix:<6}{on_path.sum():>6}{used.sum():>6}  {np.median(res):>7.3f}"
                f"{np.percentile(res, 90):>7.3f}{res.max():>7.3f}  {abs(t):>8.3f}{gap:>8.3f}"
                f"  {'PASS' if ok else 'FAIL'}"
            )
    for name, table in rows.items():
        print(
            f"\n{name} path\n{'':6}{'near':>6}{'fit':>6}  {'median':>7}{'p90':>7}{'max':>7}  "
            f"{'spawn m':>8}{'goal m':>8}  verdict"
        )
        print("\n".join(table))


if __name__ == "__main__":
    main()
