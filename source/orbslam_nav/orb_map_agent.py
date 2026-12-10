"""
``map_agent.MapAgent``'s navigation (planner, navigator, controller, homing, wall guard) on the
ORB-SLAM3 map: ``MapLocaliser`` gives it the ORB-SLAM3 localiser behind the interface of
``localiser.Localiser``, and ``OrbStore`` the keyframes' planar poses (spawn frame, one route per
exploration route) and the map points' occupancy grid in place of the frozen map. The goal is
``orbslam_nav.goal.find_goal``. Nothing in map_agent.py changes.

Run it with eval/eval_orb_agent.py --agent orb_map, or on a session:

    uv run source/orbslam_nav/orb_map_agent.py --challenge <id> --data data/<id>
    uv run source/orbslam_nav/orb_map_agent.py --test-local --data data/<id>   # offline, no session

The atlas is the one of build_map.py in the data folder (--atlas-suffix picks a variant:
orb_atlas<suffix>.osa, orb_map<suffix>.npz).

Each run is logged (--no-log to disable) as map_agent.py's are, to
results/runs/<challenge>/<timestamp>/: images/<tick>.png and events.jsonl (MapAgent's row per
tick plus ``orb_row``: ORB-SLAM3's tracking state, tracked points and map, where the pose came
from, the relocalisation attempted on the frame, the fix gating's verdict, the plan) and
setup.json (the atlas, its maps and keyframes, how the goal was found: per view the retrieved
frames, inliers, pose and vote group, and the
method). eval/eval_orb_runlog.py reads them.

With ``orb_hybrid`` the localiser is ``HybridLocaliser``: MapAgent's own ``Localiser`` (the wall
view for the snap and the wall guard, the fix gating: jump gate, two-fix confirmation, sigma
blending) with its prediction from ``OrbOdometry`` (a temporary ORB-SLAM3 map, every tick, with the
snap and the gate of --orb-odometry) and its fixes from ORB-SLAM3 in localisation mode on the atlas,
the pose of every tick it is OK on. It is never lost: between fixes it dead-reckons.

Differences from the frozen-map agent: the planner has no SIFT link filter (the ORB map keeps no
frames), the wall guard reads the ORB depth image (the centre columns are near when known and
under ``Config.guard_m`` in most of them), the turn rate is the default, and a lost frame holds
the pose advanced by the nominal motion (no recovery).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

if __name__ == "__main__":
    # run as a script this folder leads sys.path, and its localiser.py, planner.py, goal.py ...
    # would shadow the modules of source/ that the agent builds on
    sys.path[:] = [
        p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent
    ]
from types import SimpleNamespace

import cli
import geometry
import localiser as sift_localiser
import numpy as np
from geometry import Camera, FloorMask
from localiser import Estimate, grey_difference, grey_small
from map_agent import (
    FLOOR_MASK_PATH,
    ROOT,
    SERVO_MIN_MATCHES,
    Config,
    MapAgent,
    RunLog,
    goal_views,
    local_data_dir,
    pose_text,
)
from mapping import HORIZON_SHIFT_PX
from navigator import Navigator
from orbslam_nav.agent import WALL_M, wall_near
from orbslam_nav.build_map import atlas_path, built, frame_of, map_path, suffix
from orbslam_nav.goal import METHODS, Goal, find_goal
from orbslam_nav.localiser import NOMINAL, Localiser
from orbslam_nav.odometry import OrbOdometry
from orbslam_nav.planner import LINK_M, RES_M, TURN_M_PER_RAD, Planner
from planner import PlaceGraph
from servo import Servo
from vis_nav_sdk import run

GUARD_M = WALL_M
"""The wall guard's range with this localiser: ``Config.guard_m`` is compared to 0 or inf."""


class Grid:
    """The occupancy grid as planner.crosses_occupied reads it (``occupied()[row, col]``, row
    along y), square."""

    def __init__(self, planner: Planner) -> None:
        cells = planner.grid.T
        side = max(cells.shape)  # planner.crosses_occupied reads a square grid: pad with free
        self.cells = np.pad(cells, ((0, side - cells.shape[0]), (0, side - cells.shape[1])))
        self.origin = tuple(planner.corner)
        self.res = RES_M

    def occupied(self) -> np.ndarray:
        return self.cells


class OrbStore:
    """What PlaceGraph reads of a frozen map: ``poses`` per route (keyframes) and ``grid``."""

    def __init__(self, data: Path, planner: Planner) -> None:
        with np.load(map_path(data)) as saved:
            main = saved["kf_map"] == saved["kf_map"][int(np.argmin(saved["kf_time"]))]
            time = saved["kf_time"][main]  # the planner's keyframes: the main map's
            order = np.argsort(time)
            route, _ = frame_of(time[order], saved["lengths"])
        self.poses = [planner.poses[route == r] for r in np.unique(route)]
        self.grid = Grid(planner)


class MapLocaliser:
    """``orbslam_nav.localiser.Localiser`` (or the oracle) as MapAgent's ``Localiser``."""

    def __init__(self, inner, floor: FloorMask) -> None:
        self.inner, self.floor = inner, floor
        self.ok = False
        self.pose = (0.0, 0.0, 0.0)
        self.grey = None
        self.grey_diff = math.nan
        self.previous = None
        """The latest frame's wall range, as ``.points`` (MapAgent reads the middle one)."""
        self.focus = None
        self.source = "orb"

    @property
    def tracked(self) -> int:
        return self.inner.tracked

    def step(self, image: np.ndarray, action: str | None = None) -> Estimate:
        pose, self.ok = self.inner.step(image, action)
        grey = grey_small(image)
        self.grey_diff = math.nan if self.grey is None else grey_difference(self.grey, grey)
        self.grey = grey
        near = wall_near(self.inner.depth)
        self.previous = SimpleNamespace(points=np.array([[0.0 if near else math.inf, 0.0]]))
        pose = self.pose if pose is None else tuple(pose)
        jump = math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1])
        self.pose = pose
        return Estimate(*pose, 0.0, False, jump, None, 0, not self.ok)

    def turn_rate(self) -> None:
        return None

    def close(self) -> None:
        self.inner.close()


class HybridLocaliser(sift_localiser.Localiser):
    """``localiser.Localiser`` with ORB-SLAM3 odometry as the prediction (``OrbOdometry``) and
    ORB-SLAM3 localisation on the atlas (``inner``, ``orbslam_nav.localiser.Localiser``) as the
    fix: its pose each tick it is OK on, offered to the fix gating of the base class. No lost
    state, and a fix every tick (the gating's two-fix confirmation then takes two ticks)."""

    def __init__(self, inner, odometry: OrbOdometry, camera: Camera, floor: FloorMask) -> None:
        super().__init__(
            None,
            camera,
            floor,
            motion=NOMINAL,
            fix_every=1,
            lost_ticks=10**9,
            lost_sigma=math.inf,
        )
        self.inner, self.odometry = inner, odometry
        self.fix_pose = None
        self.ok = False
        """ORB-SLAM3 localised this tick's frame on the atlas."""
        self.fix_ticks: list[int] = []
        """The ticks of the accepted fixes."""
        self.sources: dict[str | None, int] = {}
        """Ticks by how they were predicted (``source``)."""

    @property
    def tracked(self) -> int:
        return self.inner.tracked

    def step(self, frame: np.ndarray, action: str | None = None) -> Estimate:
        self.supplied = self.odometry.step(frame)
        pose, self.ok = self.inner.step(frame, action)
        self.fix_pose = tuple(pose) if self.ok else None
        estimate = super().step(frame, action)
        self.sources[self.source] = self.sources.get(self.source, 0) + 1
        if estimate.fixed:
            self.fix_ticks.append(self.ticks)
        return estimate

    def _fix(self, view):
        return None if self.fix_pose is None else (self.fix_pose, 1.0)

    def close(self) -> None:
        self.inner.close()
        self.odometry.close()


class OrbRunLog(RunLog):
    """``map_agent.RunLog`` whose rows also hold ``extra()``: the agent's ORB-SLAM3 fields."""

    def __init__(self, directory: Path, extra: Callable[[], dict]) -> None:
        self.extra = extra
        super().__init__(directory)

    def add(self, image: np.ndarray, row: dict) -> None:
        super().add(image, {**row, **self.extra()})


def setup_record(data: Path, found: Goal | None, trace: list, method: str, hybrid: bool) -> dict:
    """What the run's setup.json holds: the atlas and its maps, and how the goal was found (per
    view the frames retrieved and tried, the goal's pose by the view, its inliers and whether the
    view is in the group that voted for the goal)."""
    with np.load(map_path(data)) as saved:
        maps, counts = np.unique(saved["kf_map"], return_counts=True)
        main = int(saved["kf_map"][int(np.argmin(saved["kf_time"]))])
    views = [] if found is None else found.views
    return {
        "atlas_suffix": suffix(),
        "atlas": str(atlas_path(data).resolve().with_suffix(".osa")),
        "keyframes_file": str(map_path(data).resolve()),
        "hybrid": hybrid,
        "maps": {int(m): int(n) for m, n in zip(maps, counts, strict=True)},
        "spawn_map": main,
        "goal_method": method,
        "goal": None
        if found is None
        else {
            "pose_xyyaw_rad": [found.x, found.y, found.yaw],
            "method_used": found.source or "frames",
            "chosen_view": found.k,
            "inliers": found.inliers,
            "vote_group": list(found.group),
        },
        "views": [
            {
                "view": v.k,
                "pose_xyyaw_rad": None if v.pose is None else [float(x) for x in v.pose],
                "inliers": v.inliers,
                "in_vote_group": v.agrees,
                **(trace[v.k] if v.k < len(trace) else {}),
            }
            for v in views
        ],
    }


class OrbMapAgent(MapAgent):
    def __init__(
        self,
        data: Path,
        nav_mapping: bool = False,
        goal_method: str = "frames",
        config: Config | None = None,
        orb_hybrid: bool = False,
        log_root: Path | None = None,
    ) -> None:
        self.data, self.nav_mapping, self.goal_method = Path(data), nav_mapping, goal_method
        self.log_root = log_root
        self.orb_hybrid = orb_hybrid
        self.config = config or (Config() if orb_hybrid else Config(guard_m=GUARD_M))
        self.root = self.data
        orb = Planner(self.data)
        self.planner = PlaceGraph(
            OrbStore(self.data, orb),
            place_every=1,
            link_m=LINK_M,
            turn_cost=TURN_M_PER_RAD,
            min_inliers=0,
        )
        self.floor = FloorMask.load(FLOOR_MASK_PATH)
        camera = dict(geometry.CAMERA)
        self.camera = Camera({**camera, "cy": camera["cy"] + HORIZON_SHIFT_PX})
        self.turn_rate = 3.4375
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.ticks, self.losses, self.guards = [], [], []
        """A row per tick, per loss (a run of frames not localised) and per guard event."""
        self.lost_frames = self.plans = self.lost_run = 0

    def find_goal(self, targets: list[np.ndarray]):
        self.goal_trace = []
        return find_goal(self.data, targets, self.goal_method, trace=self.goal_trace)

    def open_localiser(self):
        if self.orb_hybrid:
            inner = Localiser(self.data, flags={"Tracking.LogGeometry": 1})
            odometry = OrbOdometry()
            odometry.reset()
            return HybridLocaliser(inner, odometry, self.camera, self.floor)
        inner = Localiser(self.data, flags={"Tracking.LogGeometry": 1}, mapping=self.nav_mapping)
        return MapLocaliser(inner, self.floor)

    def setup(self, info) -> None:
        self.reset()
        self.localiser = self.open_localiser()
        found = self.find_goal(info.targets)
        self.found_goal = found
        self.goal = None if found is None else (found.x, found.y, found.yaw)
        if self.goal is not None:
            self.navigator = Navigator(
                self.planner, self.localiser, self.goal, lookahead_m=self.config.lookahead_m
            )
        self.servo = Servo(self.camera.fx, cx=self.camera.cx, min_matches=SERVO_MIN_MATCHES)
        self.goal_features = [self.servo.features(t) for t in info.targets]
        if self.log_root is not None:
            directory = self.log_root / time.strftime("%Y%m%dT%H%M%S")
            self.run_log = OrbRunLog(directory, self.orb_row)
            record = setup_record(
                self.data, found, self.goal_trace, self.goal_method, self.orb_hybrid
            )
            (directory / "setup.json").write_text(json.dumps(record, indent=1))
            print(f"run log: {directory}", flush=True)

    def orb_row(self) -> dict:
        """The tick's ORB-SLAM3 fields of the run log (``localiser`` has stepped on the frame)."""
        loc, e = self.localiser, self.update.estimate
        inner = loc.inner
        if self.orb_hybrid:
            source = (
                "orb_fix"
                if e.fixed
                else "orb_odometry"
                if loc.source == "orb"
                else "dead_reckoning"
            )
            fix = e.status or ("rejected" if e.rejected else None)
        else:
            source = "orb" if loc.ok else "dead_reckoning"
            fix = "accepted" if loc.ok else None  # no gating: every localised pose is taken
        reloc = inner.reloc
        path = self.update.path
        return {
            "orb_state": inner.state,
            "orb_pose": loc.ok,
            "pose_source": source,
            "tracked_points": inner.points,
            "orb_map_id": inner.map_id,
            "relocalisation": {
                "attempted": reloc is not None,
                "accepted": None if reloc is None else reloc["accepted"],
                "candidate_kfs": None if reloc is None else reloc["kfs"],
                "candidate_maps": None if reloc is None else reloc["maps"],
                "inliers": None if reloc is None else reloc["inliers"],
                "good": None if reloc is None else reloc["good"],
                "map": None if reloc is None else reloc["map"],
            },
            "fix_status": fix,
            "fix_rejected": e.rejected,
            "plan_nodes": None if path is None else len(path.nodes),
            "plan_length_m": None if path is None else float(path.length),
        }

    def finish(self, result) -> None:
        self.result = result
        if self.run_log is not None:
            self.run_log.close()
            self.run_log = None
        if self.localiser is not None:
            self.localiser.close()
            self.localiser = None

    def loss_context(self) -> dict:
        """More to log with a loss (the evaluation adds what only the simulator knows)."""
        return {}

    def tick_context(self) -> dict:
        """More to log with every tick (likewise)."""
        return {}

    def act(self, obs):
        arrived = self.last
        action, repeat = super().act(obs)
        ok = self.localiser.ok
        if ok and self.lost_run:
            self.losses[-1]["recovered_ticks"], self.lost_run = self.lost_run, 0
        elif not ok:
            if not self.lost_run:
                self.losses.append(
                    {
                        "tick": self.tick,
                        "action": arrived,
                        "tracked": self.localiser.tracked,
                        "recovered_ticks": None,
                        **self.loss_context(),
                    }
                )
            self.lost_run += 1
            self.lost_frames += 1
        update = self.update
        self.plans += update.replan is not None
        if self.guarded:
            x, y, _ = update.estimate[:3]
            self.guards.append({"tick": self.tick, "x": x, "y": y})
        goal = self.goal
        self.ticks.append(
            {
                "tick": self.tick,
                "mode": self.mode,
                "plan_len": 0 if update.path is None else len(update.path.nodes),
                "dist_est": (
                    math.nan
                    if goal is None
                    else math.hypot(update.estimate.x - goal[0], update.estimate.y - goal[1])
                ),
                "ok": int(ok),
                "action": arrived,
                **self.tick_context(),
            }
        )
        return action, repeat


def report_local(data: Path, goal_method: str, orb_hybrid: bool) -> None:
    """Load the atlas and the planner, find the goal of ``data/target.jpg`` (four views side by
    side) and print what there is: timings, maps, keyframes and the goal pose. No session."""
    t = time.perf_counter()
    agent = OrbMapAgent(data, goal_method=goal_method, orb_hybrid=orb_hybrid)
    timings = {"agent (map, planner)": time.perf_counter() - t}
    t = time.perf_counter()
    trace: list = []
    found = find_goal(data, goal_views(data), goal_method, trace=trace)
    timings["find_goal"] = time.perf_counter() - t
    print("stage wall time:")
    for name, seconds in timings.items():
        print(f"  {name}: {seconds:.2f} s")
    with np.load(map_path(data)) as saved:
        maps, counts = np.unique(saved["kf_map"], return_counts=True)
        lengths = saved["lengths"]
    print(f"atlas {map_path(data).name}: {counts.sum()} keyframes in {len(maps)} map(s)")
    for m, n in zip(maps.tolist(), counts.tolist(), strict=True):
        print(f"  map {m}: {n} keyframes")
    print("frames per route: " + ", ".join(str(n) for n in lengths))
    print(f"planner: {len(agent.planner.poses)} keyframes (the main map's)")
    print(f"atlas suffix {suffix() or '(none)'}: {atlas_path(data).with_suffix('.osa')}")
    record = setup_record(data, found, trace, goal_method, orb_hybrid)
    for v in record["views"]:
        tried = v.get("retrieved", [])
        print(
            f"  view {v['view']}: {len(tried)} frames retrieved, "
            f"{sum(r['inliers'] is not None for r in tried)} matched, pnp "
            f"{[p['inliers'] for p in v.get('pnp', [])]}, pose {v['pose_xyyaw_rad']}, "
            f"{v['inliers']} inliers, in vote group {v['in_vote_group']}, frame {v.get('frame')}"
        )
    if found is None:
        print("goal pose: none")
        return
    print(f"goal pose (spawn frame): {pose_text(found)}")
    print(
        f"  found by {found.source or 'frames'}, view {found.k}, {found.inliers} inliers, "
        f"views agreeing {list(found.group)}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = cli.parser(__doc__)
    parser.add_argument(
        "--test-local",
        action="store_true",
        help="load the atlas, find the goal and print timings, maps and the goal pose; no session",
    )
    parser.add_argument("--data", default=None, help="exploration data directory")
    parser.add_argument(
        "--atlas-suffix",
        default=None,
        help="the atlas variant of build_map.py (orb_atlas<suffix>.osa), default the unsuffixed",
    )
    parser.add_argument("--goal-method", choices=METHODS, default="frames")
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="do not save the run's frames, events.jsonl, setup.json",
    )
    parser.add_argument(
        "--orb-hybrid",
        action="store_true",
        help="ORB-SLAM3 odometry predicts and ORB-SLAM3 localisation fixes (HybridLocaliser)",
    )
    args = parser.parse_args(argv)
    if args.atlas_suffix is not None:
        os.environ["ORB_CACHE_SUFFIX"] = args.atlas_suffix
    if args.test_local:
        data = local_data_dir(args)
        if not built(data):
            raise SystemExit(f"{data} has no atlas: run orbslam_nav/build_map.py")
        report_local(data, args.goal_method, args.orb_hybrid)
        return
    data = cli.exploration_data(args, args.data)
    if not built(data):
        raise SystemExit(f"{data} has no atlas: run orbslam_nav/build_map.py")
    challenge = cli.challenge(args)
    log_root = None if args.no_log else ROOT / "results" / "runs" / challenge.replace(":", "-")
    agent = OrbMapAgent(
        data, goal_method=args.goal_method, orb_hybrid=args.orb_hybrid, log_root=log_root
    )
    result = run(agent, challenge, **cli.run_options(args))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
