"""
What a ColmapMapAgent run did, from its run log, and what its planner does offline.

    uv run source/eval/eval_colmap_run.py --log data/logs/colmap/<id>/<timestamp> --data data/<id>

Prints (1) the ticks by mode (navigate, homing, recover: the guard-mode run after a stall
recovery, other: wall-guard retreats, the check-in) with forward / backward / turn ticks and the
estimated metres driven (the estimate's step after each tick, the ticks of an accepted fix left
out, as the fix's jump is not driving); (2) the replans; (3) the fixes and the lost events; (4)
plans from the spawn (0, 0, 0) to the run's goal, offline, for the planner as the run built it,
variants of its grid and link filter, and the map agent's own PlaceGraph; (5) results/colmap/<id>/
run.png; (6) the images whose alignment-A pose is over RESIDUAL_M from the map agent's.

The log keeps no plans: each replan is planned again from the logged estimate of its tick to the
goal, without the edges a repeated stall recovery blocked (the log says how many there were). The
log keeps no failed fixes either: a fix is tried every FIX_EVERY ticks and every tick once homing
has begun, and a tried tick with no accepted or held status was not placed by the PnP.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from colmap_nav import colmap_map, config
from colmap_nav.colmap_map import ColmapMap, Grid
from colmap_nav.colmap_map_agent import (
    LINK_POINTS,
    ColmapMapAgent,
    ColmapPlaceGraph,
    links_path,
    sift_store,
)
from colmap_nav.planar_ba import align_to_map
from frozen_map import MAP_NAME
from goal import find_goal
from localiser import FIX_EVERY, HOLD_TICKS
from map_agent import Config, MapAgent, goal_views, planner_options, pose_text
from paths import ROOT

MODES = ("navigate", "homing", "recover", "other")
RESIDUAL_M = 1.0
STEP_M, TURN_RAD = 0.03, math.radians(3.4375)
SPAWN = (0.0, 0.0, 0.0)
GRID_POINTS = (3, 6, 24)


def load_rows(log: Path) -> list[dict]:
    return [json.loads(line) for line in (log / "events.jsonl").read_text().splitlines()]


def mode_labels(rows: list[dict]) -> list[str]:
    """Per tick: navigate (nav), homing (home), recover (the guard-mode run that a stall recovery
    began) or other (the rest: wall-guard retreats, the check-in)."""
    labels, recovering = [], False
    for r in rows:
        if r["controller_mode"] != "guard":
            recovering = False
        elif r["recovery"] in ("no_floor", "no_motion"):
            recovering = True
        if r["returned_action"] == "CHECKIN":
            label = "other"
        elif r["controller_mode"] == "nav":
            label = "navigate"
        elif r["controller_mode"] == "home":
            label = "homing"
        else:
            label = "recover" if recovering else "other"
        labels.append(label)
    return labels


def report_modes(rows: list[dict], labels: list[str], xy: np.ndarray) -> None:
    print("1. ticks by mode")
    step = np.hypot(*np.diff(xy, axis=0).T)
    accepted = np.array([r["localization_status"] == "accepted" for r in rows])
    kinds = {"FORWARD": "forward", "BACKWARD": "backward", "LEFT": "turn", "RIGHT": "turn"}
    print(
        f"  {'mode':9s} {'ticks':>6s} {'forward':>8s} {'backward':>9s} {'turn':>6s} {'metres':>7s}"
    )
    for mode in MODES:
        idx = [i for i, label in enumerate(labels) if label == mode]
        count = {
            k: sum(kinds.get(rows[i]["returned_action"]) == k for i in idx)
            for k in set(kinds.values())
        }
        metres = sum(step[i] for i in idx if i < len(step) and not accepted[i + 1])
        print(
            f"  {mode:9s} {len(idx):6d} {count['forward']:8d} {count['backward']:9d} "
            f"{count['turn']:6d} {metres:7.2f}"
        )
    print(f"  {'all':9s} {len(rows):6d}")


def report_replans(rows: list[dict], graph, goal: tuple) -> list[tuple[int, str, object]]:
    """Each replan planned again from its tick's estimate: ``(tick, reason, Path)``."""
    print("2. replans (planned again from the logged estimate, no blocked edges)")
    blocked = sum(bool(r["recovery_blocked_edge"]) for r in rows)
    print(f"  recoveries that blocked an edge: {blocked}")
    plans = []
    for r in rows:
        if r["replan"] is None:
            continue
        path = graph.plan(tuple(r["estimated_pose_xyyaw_rad"]), goal)
        plans.append((r["index"], r["replan"], path))
        size = "no path" if path is None else f"{path.length:6.2f} m {len(path.nodes):4d} nodes"
        print(f"  tick {r['index']:4d}  {r['replan']:11s} {size}")
    reasons = {}
    for _, reason, _ in plans:
        reasons[reason] = reasons.get(reason, 0) + 1
    first = plans[0][2]
    print(f"  {len(plans)} replans: {reasons}")
    print(f"  initial plan: {first.length:.2f} m, {len(first.nodes)} nodes")
    return plans


def tried(rows: list[dict]) -> np.ndarray:
    """Whether a fix was tried on each tick: every FIX_EVERY ticks, every tick after homing began
    (the localiser's focus is set in the decision of the first homing tick)."""
    home = [i for i, r in enumerate(rows) if r["controller_mode"] == "home"]
    start = home[0] if home else len(rows)
    return np.array([(i + 1) % FIX_EVERY == 0 or i > start for i in range(len(rows))])


def report_fixes(rows: list[dict]) -> None:
    print("3. fixes")
    n = len(rows)
    held = [r for r in rows if r["localization_status"] == "held"]
    attempts = {r["hold_confirmation"]["held_tick"]: r for r in rows if r["hold_confirmation"]}
    rejected = []
    for r in held:
        # the localiser's ticks count from 1, the log's index from 0
        attempt = attempts.get(r["index"] + 1)
        if attempt is None:
            rejected.append(r["index"] + HOLD_TICKS + 1)
        elif not attempt["hold_confirmation"]["agreed"]:
            rejected.append(attempt["index"])
    status = np.array([r["localization_status"] or "" for r in rows])
    tries = tried(rows)
    columns = {
        "accepted": status == "accepted",
        "held": status == "held",
        "rejected": np.isin(np.arange(n), rejected),
        "not placed": tries & (status == ""),
    }
    print("  per 100 ticks (rejected: held fixes dropped unconfirmed, on the tick they were)")
    print(f"  {'ticks':>9s} " + " ".join(f"{k:>10s}" for k in columns))
    for a in range(0, n, 100):
        cells = " ".join(f"{int(v[a : a + 100].sum()):10d}" for v in columns.values())
        print(f"  {a:4d}-{min(a + 99, n - 1):4d} {cells}")
    print(f"  {'total':>9s} " + " ".join(f"{int(v.sum()):10d}" for v in columns.values()))
    print(f"  fixes tried (derived): {int(tries.sum())}")
    jumps = [
        (r["index"], r["localization_jump_m"])
        for r in rows
        if r["localization_status"] == "accepted"
    ]
    values = np.array([j for _, j in jumps])
    print(
        f"  jump per accepted fix (m): n {len(values)}, median {np.median(values):.3f}, "
        f"p90 {np.percentile(values, 90):.3f}, max {values.max():.3f}, "
        f"over 0.1 m: {(values > 0.1).sum()}"
    )
    for a in range(0, len(jumps), 6):
        print("   " + "  ".join(f"{t}:{j:.3f}" for t, j in jumps[a : a + 6]))
    lost = np.array([r["localization_lost"] for r in rows])
    edges = np.diff(np.concatenate([[0], lost.astype(int), [0]]))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        after = next((t for t, _ in jumps if t >= a), None)
        jump = dict(jumps).get(after)
        print(
            f"  lost: tick {a}, {b - a} ticks (to {b - 1}), first accepted fix after it "
            f"{'none' if after is None else f'tick {after}, jump {jump:.3f} m'}"
        )
    if not lost.any():
        print("  no lost event")


def variant_row(label: str, planner, goal: tuple) -> None:
    path = planner.plan(SPAWN, goal)
    if path is None:
        print(f"  {label:58s} no path")
        return
    turns = path.turning()
    steps = path.length / STEP_M + turns / TURN_RAD
    print(f"  {label:58s} {path.length:7.2f} {len(path.nodes):6d} {turns:9.2f} {steps:8.0f}")
    return path


def wall_xy(data: Path, model: str) -> np.ndarray:
    """The model's wall points (x, y) in alignment A, as ColmapMap makes its grid from."""
    recon = pycolmap.Reconstruction(data / "colmap" / "sparse" / model / "0")
    with np.load(data / MAP_NAME) as saved:
        agent = [saved[f"poses_{r}"] for r in range(int(saved["routes"]))]
    align_to_map(recon, agent)
    xyz = np.array([p.xyz for p in recon.points3D.values()])
    low, high = config.WALL_Z_M
    return xyz[(xyz[:, 2] > low) & (xyz[:, 2] < high), :2]


def with_grid(colmap: ColmapMap, xy: np.ndarray, points: int) -> ColmapMap:
    """A copy of ``colmap`` whose grid needs ``points`` points a cell."""
    variant, kept = copy.copy(colmap), colmap_map.OCCUPIED_POINTS
    colmap_map.OCCUPIED_POINTS = points
    try:
        variant.grid = Grid(xy)
    finally:
        colmap_map.OCCUPIED_POINTS = kept
    return variant


def report_plans(
    agent: ColmapMapAgent, data: Path, goal: tuple, place_every: int, model: str
) -> dict[str, object]:
    print("4. offline plans from the spawn (0, 0, 0)")
    print(f"  goal used {goal[0]:.2f}, {goal[1]:.2f}, {math.degrees(goal[2]):.0f} deg")
    print(f"  {'variant':58s} {'m':>7s} {'nodes':>6s} {'turn rad':>9s} {'steps':>8s}")
    options = planner_options(agent.config, agent.motion)
    paths = {}
    paths["run"] = variant_row(
        f"colmap as run (grid {colmap_map.OCCUPIED_POINTS} points, {LINK_POINTS} shared)",
        agent.planner,
        goal,
    )
    xy = wall_xy(data, model)
    for points in GRID_POINTS:
        planner = ColmapPlaceGraph(
            with_grid(agent.colmap, xy, points),
            place_every=place_every,
            min_inliers=LINK_POINTS,
            **options,
        )
        paths[f"grid {points}"] = variant_row(
            f"colmap, grid {points} points, {LINK_POINTS} shared", planner, goal
        )
    planner = ColmapPlaceGraph(agent.colmap, place_every=place_every, min_inliers=0, **options)
    paths["no filter"] = variant_row(
        f"colmap, grid {colmap_map.OCCUPIED_POINTS} points, link filter off", planner, goal
    )
    planner = ColmapPlaceGraph(
        agent.colmap,
        link_filter="sift",
        sift=sift_store(data, agent.floor),
        place_every=place_every,
        min_inliers=LINK_POINTS,
        cache_path=links_path(data, model, place_every),
        **options,
    )
    paths["sift filter"] = variant_row("colmap, sift link filter", planner, goal)
    mapper = MapAgent(data, config=Config(link_m=0.25))
    found = find_goal(
        goal_views(data), mapper.store, mapper.camera, mapper.floor, photographed=True
    )
    print(f"  map agent's find_goal: {pose_text(found)}")
    own = (found.x, found.y, found.yaw)
    paths["map agent, own goal"] = variant_row(
        "map agent PlaceGraph, to its own goal", mapper.planner, own
    )
    paths["map agent, colmap goal"] = variant_row(
        "map agent PlaceGraph, to the colmap goal", mapper.planner, goal
    )
    return paths


def plot(
    path: Path,
    agent: ColmapMapAgent,
    rows: list[dict],
    labels: list[str],
    xy: np.ndarray,
    plans: list,
    mapper_paths: dict,
    goal: tuple,
) -> None:
    grid = agent.colmap.grid
    n = grid.cells.shape[0]
    fig, ax = plt.subplots(figsize=(11, 9))
    ox, oy = grid.origin
    ax.imshow(
        grid.cells,
        origin="lower",
        extent=[ox, ox + n * grid.res, oy, oy + n * grid.res],
        cmap="Greys",
        alpha=0.5,
    )
    colours = {
        "navigate": "tab:blue",
        "homing": "tab:green",
        "recover": "tab:red",
        "other": "tab:orange",
    }
    for mode in MODES:
        keep = np.array([label == mode for label in labels])
        ax.scatter(
            xy[keep, 0], xy[keep, 1], s=4, c=colours[mode], label=f"estimate: {mode}", zorder=3
        )
    for _, _, p in plans[1:]:
        if p is not None:
            ax.plot(*p.waypoints[:, :2].T, c="tab:purple", lw=0.8, alpha=0.2, zorder=2)
    initial = plans[0][2]
    ax.plot(*initial.waypoints[:, :2].T, c="k", lw=2, label="initial plan", zorder=4)
    for key, style, label in (
        ("map agent, own goal", "--", "map agent plan, its own goal"),
        ("map agent, colmap goal", ":", "map agent plan, colmap goal"),
    ):
        p = mapper_paths.get(key)
        if p is not None:
            ax.plot(*p.waypoints[:, :2].T, style, c="tab:brown", lw=1.8, label=label, zorder=4)
    ax.arrow(
        goal[0],
        goal[1],
        0.15 * math.cos(goal[2]),
        0.15 * math.sin(goal[2]),
        width=0.02,
        color="m",
        zorder=5,
    )
    ax.scatter([goal[0]], [goal[1]], marker="*", s=200, c="m", label="goal", zorder=5)
    points = np.concatenate([xy, initial.waypoints[:, :2], [goal[:2]]])
    lo, hi = points.min(axis=0) - 0.5, points.max(axis=0) + 0.5
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.set_title("ColmapMapAgent run: occupancy grid, estimate by mode, plans (faint: replans)")
    ax.legend(loc="upper left", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"5. plot: {path}")


def report_residuals(agent: ColmapMapAgent, data: Path) -> None:
    print(f"6. images whose alignment-A pose is over {RESIDUAL_M:g} m from the map agent's")
    colmap = agent.colmap
    with np.load(data / MAP_NAME) as saved:
        agent_xy = [saved[f"poses_{r}"][:, :2] for r in range(int(saved["routes"]))]
    residual = np.array(
        [
            math.dist(colmap.xy[n], agent_xy[colmap.route[n]][colmap.frame[n]])
            for n in range(len(colmap))
        ]
    )
    over = residual > RESIDUAL_M
    print(f"  {int(over.sum())} of {len(colmap)} images, max {residual.max():.2f} m")
    for r in range(len(agent_xy)):
        rows = np.flatnonzero(colmap.route == r)
        flags = over[rows]
        edges = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            frames = colmap.frame[rows[a:b]]
            print(f"  route {r}: frames {frames[0]}-{frames[-1]} ({b - a} images)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", default="global_manhattan_bound")
    p.add_argument("--place-every", type=int, default=1)
    p.add_argument("--link-filter", choices=("sift", "shared"), default="sift")
    args = p.parse_args()
    rows = load_rows(args.log)
    xy = np.array([r["estimated_pose_xyyaw_rad"][:2] for r in rows])
    goal = tuple(rows[0]["estimated_goal_xyyaw_rad"])
    labels = mode_labels(rows)
    agent = ColmapMapAgent(
        args.data,
        model=args.model,
        place_every=args.place_every,
        link_filter=args.link_filter,
    )

    report_modes(rows, labels, xy)
    plans = report_replans(rows, agent.planner, goal)
    report_fixes(rows)
    paths = report_plans(agent, args.data, goal, args.place_every, args.model)
    plot(
        ROOT / "results" / "colmap" / args.data.name / "run.png",
        agent,
        rows,
        labels,
        xy,
        plans,
        paths,
        goal,
    )
    report_residuals(agent, args.data)


if __name__ == "__main__":
    main()
