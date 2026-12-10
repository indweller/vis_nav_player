"""
The ORB-SLAM3 agent (orbslam_nav/agent.py) on the dev-like goals of a recording, scored by the
challenge's card.

    uv run source/eval/eval_orb_agent.py
    uv run source/eval/eval_orb_agent.py --data data/eval/dev_like/10-c1 --goals 4 --jobs 2

The goals, the sessions (31x31 maze, msaa 4, the goal's photos, JPEG-encoded frames) and the
scoring are eval_dev_like's: goal 0 is the simulator's own target, goals 1.. random free cells
with a random yaw, one run each, the recording's maze seed (the leading digits of its folder's
name) and motion seed. The recording needs its atlas (orbslam_nav/build_map.py). Each run is its
own process; --jobs run at once.

--nav-mapping and --goal-method are the agent's (orbslam_nav/agent.py). Writes
results/orbslam/eval/<seed>/losses.csv, a row per loss of localisation (the localiser stopped
localising after it had): the goal, the tick, the action taken, the true distance (m) to the
nearest wall and ahead to the wall along the heading, the points tracked before it and the ticks
until it localised again (empty: never). With --nav-mapping both files are
``*_nav_mapping.csv``; --tag _v3 makes them runs_v3.csv and losses_v3.csv.

Writes results/orbslam/eval/<seed>/runs.csv, a row per run: the goal, the outcome and check-in
reason, the points of the card, the distance (m) and heading error (degrees) at the end, the
steps taken against the shortest path's, the frames the localiser lost, the plans made, and the
goal the agent found against the truth (in the map's spawn frame).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import math
import multiprocessing
import multiprocessing.connection
import os
import re
import resource
from pathlib import Path
from unittest import mock

import cv2
import eval_dev_like
import numpy as np
import vis_nav_sim as sim
from common import textures, write_csv
from eval_dev_like import (
    MAX_STEPS,
    MOTION_SEED_OFFSET,
    MSAA,
    SUCCESS_DEG,
    SUCCESS_M,
    TARGET_HEIGHT_OFFSET,
    DevSimulator,
    Goal,
    SessionFactory,
    card,
    cell_centre,
    choose_goals,
)
from eval_orb_map import to_spawn, truth_of
from geometry import wrap
from orbslam_nav import config
from orbslam_nav.agent import OrbAgent
from orbslam_nav.build_map import built, frame_of, map_path
from orbslam_nav.depth import depth_image
from orbslam_nav.goal import METHODS
from orbslam_nav.goal import Goal as Found
from orbslam_nav.orb_map_agent import HybridLocaliser, MapLocaliser, OrbMapAgent
from scipy.spatial import cKDTree
from vis_nav_sdk import Observation, run
from vis_nav_sdk import local as sdk_local

OUT_ROOT = Path("results") / "orbslam" / "eval"
FIELDS = [
    "goal",
    "bucket",
    "outcome",
    "checkin_reason",
    "points",
    "points_distance",
    "points_heading",
    "points_spl",
    "distance_m",
    "heading_deg",
    "steps",
    "shortest_steps",
    "spl",
    "lost_frames",
    "plans",
    "found_x",
    "found_y",
    "goal_err_m",
    "goal_yaw_err_deg",
    "goal_source",
    "goal_group",
    "losses",
    "guards",
    "fixes_accepted",
    "fixes_held",
    "fixes_dropped",
    "fix_gap_median",
    "fix_gap_max",
    "orb_odometry_share",
    "orb_rejected",
]
GUARD_FIELDS = ["goal", "tick", "x", "y"]
TICK_FIELDS = [
    "goal",
    "tick",
    "mode",
    "plan_len",
    "dist_est",
    "dist_true",
    "ok",
    "action",
    "wall_m",
    "ahead_m",
]
TAIL_TICKS = 500
FIT_FRAMES = 8
LOSS_FIELDS = ["goal", "tick", "action", "wall_m", "ahead_m", "tracked", "recovered_ticks"]
AHEAD_MAX_M = 2.0
ACTIONS = ("FORWARD", "LEFT", "RIGHT", "BACKWARD")


class MapFit:
    """True world poses in the map's spawn frame, by the atlas: each tracked frame's true pose and
    map pose give the rigid transform between the two near it, and a pose is carried by the mean of
    the FIT_FRAMES nearest frames' (so the drift of the map does not matter near the robot)."""

    def __init__(self, data: Path) -> None:
        with np.load(map_path(data)) as saved:
            keep = saved["frame_map"] == saved["kf_map"][int(np.argmin(saved["kf_time"]))]
            route, index = frame_of(saved["frame_time"][keep], saved["lengths"])
            self.mapped = saved["frame_pose"][keep]
        by_route = truth_of(data)
        self.truth = np.array([by_route[r][i] for r, i in zip(route, index, strict=True)])
        self.tree = cKDTree(self.truth[:, :2])
        self.turn = wrap(self.mapped[:, 2] - self.truth[:, 2])
        c, s = np.cos(self.turn), np.sin(self.turn)
        self.shift = self.mapped[:, :2] - np.stack(
            [
                c * self.truth[:, 0] - s * self.truth[:, 1],
                s * self.truth[:, 0] + c * self.truth[:, 1],
            ],
            1,
        )

    def to_map(self, pose) -> tuple[float, float, float]:
        near = self.tree.query(np.asarray(pose[:2]), FIT_FRAMES)[1]
        turn = self.turn[near]
        c, s = np.cos(turn), np.sin(turn)
        x = c * pose[0] - s * pose[1] + self.shift[near, 0]
        y = s * pose[0] + c * pose[1] + self.shift[near, 1]
        yaw = np.arctan2(np.sin(pose[2] + turn).mean(), np.cos(pose[2] + turn).mean())
        return float(x.mean()), float(y.mean()), float(yaw)


class OracleLocaliser:
    """The simulator's true pose, in the map's frame, as a localiser that is never lost."""

    tracked = 0

    def __init__(self, fit: MapFit, truth) -> None:
        self.fit, self.truth = fit, truth
        self.depth = None

    def step(self, image: np.ndarray, action: str | None = None):
        self.depth = depth_image(image)
        return self.fit.to_map(self.truth()), True

    def close(self) -> None:
        pass


class JpegMixin:
    """An agent (OrbAgent or OrbMapAgent) on JPEG-encoded frames, as the server sends them;
    ``encode`` is a Simulator's ``jpeg``. ``oracle_pose``: the localiser is the true pose;
    ``oracle_goal``: the goal is the true one
    (both in the map frame, by ``fit``, from the goal's world pose ``goal_world``)."""

    encode = None
    truth = None
    """Called for the true world pose ``(x, y, yaw)`` of the robot."""
    walls = None
    """``(centres (n, 2), half size)`` of the occupied cells of the maze."""
    oracle_pose = oracle_goal = False
    fit = None
    goal_world = None

    def jpeg(self, image: np.ndarray) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.encode(image), np.uint8), cv2.IMREAD_COLOR)

    def find_goal(self, targets):
        if self.oracle_goal:
            x, y, yaw = self.fit.to_map(self.goal_world)
            return Found(x, y, yaw, 0, 0, [], (), "oracle")
        return super().find_goal([self.jpeg(t) for t in targets])

    def open_localiser(self):
        if self.oracle_pose:
            return self.wrap(OracleLocaliser(self.fit, self.truth))
        return super().open_localiser()

    def wrap(self, localiser):
        return localiser

    def finish(self, result) -> None:
        self.result = result  # the localiser stays open: see ``close``

    def close(self) -> None:
        super().finish(self.result)

    def loss_context(self) -> dict:
        """The true distance to the nearest wall, and ahead along the heading."""
        x, y, yaw = self.truth()
        centres, half = self.walls
        d = np.maximum(np.abs(centres - (x, y)) - half, 0.0)
        ahead = np.arange(0.0, AHEAD_MAX_M, 0.02)
        ray = np.stack([x + ahead * math.cos(yaw), y + ahead * math.sin(yaw)], 1)
        inside = (np.abs(ray[:, None] - centres[None]) <= half).all(axis=2).any(axis=1)
        return {
            "wall_m": float(np.hypot(*d.T).min()),
            "ahead_m": float(ahead[inside.argmax()]) if inside.any() else AHEAD_MAX_M,
        }

    def tick_context(self) -> dict:
        """The loss context, and the true distance to the goal."""
        x, y, _ = self.truth()
        return {
            "dist_true": math.hypot(x - self.goal_world[0], y - self.goal_world[1]),
            **self.loss_context(),
        }

    def act(self, obs: Observation):
        return super().act(dataclasses.replace(obs, image=self.jpeg(obs.image)))


class JpegAgent(JpegMixin, OrbAgent):
    pass


class JpegMapAgent(JpegMixin, OrbMapAgent):
    def wrap(self, localiser):
        return MapLocaliser(localiser, self.floor)


AGENTS = {"orb": JpegAgent, "orb_map": JpegMapAgent}


def spawn_truth(data: Path) -> np.ndarray:
    """The true world pose of route 0's first keyframe: the origin of the map's spawn frame."""
    with np.load(map_path(data)) as saved:
        first = int(np.argmin(saved["kf_time"]))
        route, frame = frame_of(saved["kf_time"][first : first + 1], saved["lengths"])
    return truth_of(data)[route[0]][frame[0]]


def run_goal(
    conn,
    data: Path,
    seed: int,
    goal: Goal,
    max_steps: int,
    nav_mapping: bool,
    goal_method: str,
    oracle_pose: bool,
    oracle_goal: bool,
    agent_name: str,
    orb_hybrid: bool = False,
) -> None:
    """One run of the agent on ``goal``, in this process. Sends ``conn`` the row of runs.csv and
    the rows of losses.csv, and only then shuts the localiser down: that may hang (the process
    then exits), which must not cost the result."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # an abort must not wedge apport
    use_maze_size(data)
    world = DevSimulator(textures(), seed, msaa=MSAA)
    agent = AGENTS[agent_name](
        data, nav_mapping, goal_method, **({"orb_hybrid": True} if orb_hybrid else {})
    )
    agent.encode = world.jpeg
    agent.oracle_pose, agent.oracle_goal, agent.goal_world = oracle_pose, oracle_goal, goal.pose
    if oracle_pose or oracle_goal:
        agent.fit = MapFit(data)
    factory = SessionFactory()
    factory.goal = goal
    agent.truth = lambda: factory.session.simulator.pose()
    agent.walls = (
        np.array(
            [cell_centre(world, tuple(int(v) for v in c)) for c in np.argwhere(world.occupancy)]
        ),
        world.cell_size / 2,
    )
    with mock.patch.object(sdk_local, "local_session", factory):
        result = run(
            agent,
            f"local:{seed}",
            viewer=False,
            quiet=True,
            check=False,
            confirm=False,
            browser=False,
            textures=textures(),
            motion_noise=sim.DEFAULT_NOISE,
            motion_seed=seed + MOTION_SEED_OFFSET,
            max_steps=max_steps,
            msaa=MSAA,
        )
    distance, heading = factory.session.distance_heading()
    steps = factory.session.simulator.steps
    spl = goal.oracle_steps / max(goal.oracle_steps, steps)
    success = result is not None and distance <= SUCCESS_M and heading <= SUCCESS_DEG
    points = card(distance, heading, spl) if result is not None else (0, 0, 0)
    found = getattr(agent, "found_goal", agent.goal)
    true = to_spawn(np.array([goal.pose]), spawn_truth(data))[0]
    nan = math.nan
    row = {
        "goal": goal.id,
        "bucket": goal.bucket,
        "outcome": "success" if success else ("miss" if result is not None else "no check-in"),
        "checkin_reason": agent.checkin_reason or "budget",
        "points": sum(points),
        "points_distance": points[0],
        "points_heading": points[1],
        "points_spl": points[2],
        "distance_m": distance,
        "heading_deg": heading,
        "steps": steps,
        "shortest_steps": goal.oracle_steps,
        "spl": spl if success else 0.0,
        "lost_frames": agent.lost_frames,
        "plans": agent.plans,
        "found_x": nan if found is None else found.x,
        "found_y": nan if found is None else found.y,
        "goal_err_m": nan if found is None else math.hypot(found.x - true[0], found.y - true[1]),
        "goal_yaw_err_deg": nan if found is None else abs(math.degrees(wrap(found.yaw - true[2]))),
        "goal_source": "" if found is None else found.source,
        "goal_group": "" if found is None else "+".join(str(k) for k in found.group),
        "losses": len(agent.losses),
        "guards": len(agent.guards),
        **hybrid_row(agent.localiser),
    }
    conn.send(
        (
            row,
            [{"goal": goal.id, **loss} for loss in agent.losses],
            [{"goal": goal.id, **tick} for tick in agent.ticks],
            [{"goal": goal.id, **guard} for guard in agent.guards],
        )
    )
    agent.close()


def use_maze_size(data: Path) -> None:
    """eval_dev_like's maze size of the recording: its folder's ``-m<size>`` (31 without)."""
    size = re.search(r"-m(\d+)", data.name)
    eval_dev_like.ROWS = eval_dev_like.COLS = int(size.group(1)) if size else 31


def hybrid_row(localiser) -> dict:
    """The fix and odometry counts of a HybridLocaliser (NaN for any other)."""
    if not isinstance(localiser, HybridLocaliser):
        return {}
    ticks = np.array(localiser.fix_ticks)
    gaps = np.diff(np.concatenate([[0], ticks])) if len(ticks) else np.array([])
    return {
        "fixes_accepted": localiser.counts["accepted"],
        "fixes_held": localiser.counts["held"],
        "fixes_dropped": localiser.counts["rejected"],
        "fix_gap_median": float(np.median(gaps)) if len(gaps) else math.nan,
        "fix_gap_max": int(gaps.max()) if len(gaps) else math.nan,
        "orb_odometry_share": localiser.sources.get("orb", 0) / max(localiser.ticks, 1),
        "orb_rejected": localiser.orb_rejected,
    }


def dev_goals(data: Path, count: int) -> tuple[int, DevSimulator, list[Goal]]:
    """The maze seed of ``data`` (the leading digits of its folder's name), its simulator and
    the ``count`` dev-like goals (the simulator's own first)."""
    seed = int(re.match(r"\d+", data.name).group())
    use_maze_size(data)
    world = DevSimulator(textures(), seed, msaa=MSAA, motion_noise=sim.DEFAULT_NOISE)
    photo_world = DevSimulator(
        textures(), seed, msaa=MSAA, camera={**world.camera, "height_offset": TARGET_HEIGHT_OFFSET}
    )
    options = argparse.Namespace(seed=seed, goals=count, goal_photo_offset=TARGET_HEIGHT_OFFSET)
    return seed, world, choose_goals(world, photo_world, truth_of(data), options)


def print_tails(rows: list[dict], ticks: list[dict]) -> None:
    """What each goal that did not succeed was doing in its last TAIL_TICKS ticks: the modes, the
    share of ticks with a plan, the distance to the goal by the estimate and in truth (min,
    median, last, metres)."""
    for row in rows:
        if row["outcome"] == "success":
            continue
        tail = [t for t in ticks if t["goal"] == row["goal"]][-TAIL_TICKS:]
        modes = collections.Counter(t["mode"] for t in tail)
        est = np.array([t["dist_est"] for t in tail], float)
        true = np.array([t["dist_true"] for t in tail], float)
        plan = np.mean([t["plan_len"] > 0 for t in tail])
        print(
            f"goal {row['goal']} last {len(tail)} ticks ({row['checkin_reason']}): "
            f"{dict(modes.most_common())}; plan {plan:.0%}; "
            f"dist by estimate min {np.nanmin(est):.2f} med {np.nanmedian(est):.2f} "
            f"last {est[-1]:.2f}; "
            f"in truth min {true.min():.2f} med {np.median(true):.2f} last {true[-1]:.2f}"
        )


def contexts(rows: list[dict]) -> list[tuple[str, np.ndarray]]:
    """The contexts of the loss table, each with the mask of the ``rows`` in it."""
    wall = np.array([r["wall_m"] for r in rows], float)
    ahead = np.array([r["ahead_m"] for r in rows], float)
    return [
        *((f"action {a}", np.array([r["action"] == a for r in rows], bool)) for a in ACTIONS),
        ("wall < 0.1 m", wall < 0.1),
        ("wall 0.1-0.3 m", (wall >= 0.1) & (wall < 0.3)),
        ("wall >= 0.3 m", wall >= 0.3),
        ("ahead < 0.3 m", ahead < 0.3),
        ("ahead >= 0.3 m", ahead >= 0.3),
    ]


def print_losses(losses: list[dict], ticks: list[dict]) -> None:
    """The losses of all runs by the action taken and the true distance to the walls, each context
    with its share of the losses and, as the baseline, its share of the frames that localised."""
    print(f"losses: {len(losses)}")
    if not losses:
        return
    back = np.array([r["recovered_ticks"] for r in losses if r["recovered_ticks"] is not None])
    print(f"  recovered: {len(back)}", end="")
    print(f", ticks to recover median {np.median(back):.0f}, max {back.max()}" if len(back) else "")
    good = [t for t in ticks if t["ok"] and t["action"] is not None]
    print(
        f"  {'context':<16}{'losses':>7}{'share':>7}{'OK frames':>11}{'share':>7}"
        f"{'recovered':>11}{'tracked':>9}"
    )
    for (name, lost), (_, fine) in zip(contexts(losses), contexts(good), strict=True):
        rows = [r for r, m in zip(losses, lost, strict=True) if m]
        tracked = np.median([r["tracked"] for r in rows]) if rows else math.nan
        print(
            f"  {name:<16}{len(rows):>7}{len(rows) / len(losses):>7.0%}"
            f"{int(fine.sum()):>11}{fine.sum() / max(len(good), 1):>7.0%}"
            f"{sum(r['recovered_ticks'] is not None for r in rows):>11}{tracked:>9.0f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/eval/dev_like/10-c1"))
    p.add_argument("--goals", type=int, default=10, help="goals, the simulator's included")
    p.add_argument("--only", default="", help="comma-separated goal ids to run (default: all)")
    p.add_argument("--jobs", type=int, default=5, help="runs at once")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--nav-mapping", action="store_true", help="the agent's, see agent.py")
    p.add_argument("--oracle-pose", action="store_true", help="the localiser is the true pose")
    p.add_argument("--oracle-goal", action="store_true", help="the goal is the true one")
    p.add_argument("--tag", default="", help="appended to the names of runs.csv and losses.csv")
    p.add_argument(
        "--agent",
        choices=sorted(AGENTS),
        default="orb_map",
        help="orb_map: orb_map_agent.py; orb: the keyframe-graph agent of agent.py",
    )
    p.add_argument("--goal-method", choices=METHODS, default="frames")
    p.add_argument(
        "--orb-hybrid",
        action="store_true",
        help="orb_map: ORB-SLAM3 odometry predicts, ORB-SLAM3 localisation fixes (HybridLocaliser)",
    )
    p.add_argument(
        "--cache-suffix",
        default="",
        help="the atlas variant (build_map.py --suffix), as $ORB_CACHE_SUFFIX",
    )
    args = p.parse_args()
    if args.cache_suffix:
        os.environ["ORB_CACHE_SUFFIX"] = args.cache_suffix
    if args.orb_hybrid and args.agent != "orb_map":
        raise SystemExit("--orb-hybrid is for --agent orb_map")
    if not built(args.data):
        raise SystemExit(f"{args.data} has no atlas: run orbslam_nav/build_map.py")
    seed, world, goals = dev_goals(args.data, args.goals)
    only = {int(g) for g in args.only.split(",") if g}
    goals = [g for g in goals if not only or g.id in only]
    rows, losses, ticks, guards = [], [], [], []
    context = multiprocessing.get_context("spawn")
    queue, running, finishing = list(goals), {}, []
    while queue or running:
        while queue and len(running) < args.jobs:
            goal = queue.pop(0)
            parent, child = context.Pipe(duplex=False)
            process = context.Process(
                target=run_goal,
                args=(
                    child,
                    args.data,
                    seed,
                    goal,
                    args.max_steps,
                    args.nav_mapping,
                    args.goal_method,
                    args.oracle_pose,
                    args.oracle_goal,
                    args.agent,
                    args.orb_hybrid,
                ),
            )
            process.start()
            child.close()
            running[parent] = (goal, process)
        for parent in multiprocessing.connection.wait(list(running)):
            goal, process = running.pop(parent)
            finishing.append(process)
            try:
                row, goal_losses, goal_ticks, goal_guards = parent.recv()
            except EOFError:  # the run died before it had a result
                print(f"goal {goal.id}: the run died", flush=True)
                continue
            rows.append(row)
            losses += goal_losses
            ticks += goal_ticks
            guards += goal_guards
            print(
                f"goal {row['goal']} ({row['bucket']}): {row['outcome']} {row['distance_m']:.2f} m "
                f"{row['heading_deg']:.0f} deg, {row['steps']} steps ({row['checkin_reason']}), "
                f"{row['points']:g} pts, {row['lost_frames']} lost frames, {row['guards']} guards, "
                f"goal err {row['goal_err_m']:.2f} m {row['goal_yaw_err_deg']:.0f} deg"
                + (f", fixes {row['fixes_accepted']}" if "fixes_accepted" in row else ""),
                flush=True,
            )
    for process in finishing:  # shutting down, or hung in it
        process.join(config.SHUTDOWN_TIMEOUT + 30)
        if process.is_alive():
            process.terminate()
    rows.sort(key=lambda r: r["goal"])
    suffix = ("_nav_mapping" if args.nav_mapping else "") + args.tag
    write_csv(OUT_ROOT / str(seed) / f"runs{suffix}.csv", FIELDS, rows)
    losses.sort(key=lambda r: (r["goal"], r["tick"]))
    write_csv(OUT_ROOT / str(seed) / f"losses{suffix}.csv", LOSS_FIELDS, losses)
    ticks.sort(key=lambda r: (r["goal"], r["tick"]))
    write_csv(OUT_ROOT / str(seed) / f"ticks{suffix}.csv", TICK_FIELDS, ticks)
    guards.sort(key=lambda r: (r["goal"], r["tick"]))
    write_csv(OUT_ROOT / str(seed) / f"guards{suffix}.csv", GUARD_FIELDS, guards)
    print_tails(rows, ticks)
    print_losses(losses, ticks)
    wins = sum(r["outcome"] == "success" for r in rows)
    print(f"points {sum(r['points'] for r in rows):g}, successes {wins}/{len(rows)}")


if __name__ == "__main__":
    main()
