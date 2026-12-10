"""
Map-based agent: follows a path on the frozen map to the goal, then homes in on the goal views.

At construction it builds (or loads) the frozen map of the exploration data (``map_graph.npz``
and the planner's ``links.npz`` cached in the data directory, the motion calibration in
``motion.json``). Each cache keeps a fingerprint of the settings it was made with and warns when
stale (caches.py); --rebuild makes all three again. At setup the goal is ``goal.find_goal`` on
the four target views (or the ``goal_override`` pose, for evaluations), the localiser starts at
the map's origin (the spawn), and a navigator plans to the goal.

The goal photos are read with goal.TARGET_CAMERA_HEIGHT's lower camera (``photographed``). The
tuning parameters are a ``Config``, each one a flag of the same name (--lookahead-m and so on).

Each tick the navigator localises (given the move just made), replans if it must, and the agent
aims at the point --lookahead-m ahead on the path. Moves are held as queues of single ticks, so
the localiser sees every frame:
  - heading error to the waypoint at most --turn-tol: FORWARD for --forward-ticks; over it: turn
    toward it for clip(round(error / turn rate), 1, --max-turn-ticks) ticks;
  - wall guard: a FORWARD with the centre column's wall range under --guard-m becomes BACKWARD
    for 2 ticks, and the path is replanned;
  - stall recovery (--no-stall-recovery disables it): a FORWARD tick is blocked when its frame
    barely differs from the last (BLOCKED_GREY); no floor at the nose (the centre of the frame's
    bottom NOSE_ROWS) only names the reason. When BLOCKED_TICKS of the last BLOCKED_WINDOW
    FORWARD ticks are blocked (turns neither count nor reset; a wall-guard or recovery queue
    running clears the count; not while homing) the agent backs up RECOVERY_BACK_TICKS ticks,
    turns RECOVERY_TURN_DEG away from the side with less floor at the nose (left if equal) and
    replans; only a repeat (an earlier recovery within navigator.BLOCK_TICKS ticks on the same
    path edge or within RECOVERY_SAME_M) also keeps that edge out of the plans for
    navigator.BLOCK_TICKS ticks. Each recovery is logged (``recovery``: its reason;
    ``recovery_blocked_edge``) and counted (HUD, ``recoveries``); after
    RECOVERY_CAP of them within RECOVERY_WINDOW ticks, a blocked streak only replans from
    scratch (``recovery``: "capped");
  - the localiser's fallback motion and the turn rate are the medians of the run's own visual
    odometry steps per action, once there are 20;
  - homing, once the estimate is within --near-m of the goal (and from then on): the localiser
    tries a fix every tick against the mapped frames within 0.5 m of the goal (its SIFT and layout
    checks). Two phases, logged per tick as ``home_phase``:
      approach: drive to the goal position, a tick at a time (FORWARD, BACKWARD, or turn toward
        it), until the estimate is within --offset-m of it;
      align: turn to the goal's yaw (from find_goal) and CHECKIN. The frame is also matched
        against the four goal views by SIFT (servo.py, at least 15 inliers, within 30 degrees of
        the estimate's yaw; the views match only within about 0.1 m of the goal), and the match
        (kept in ``view``) changes one thing: the yaw error must be under --align-deg with a
        match, under 5 degrees without. If the estimate drifts over 2 x --offset-m from the goal
        meanwhile, the agent approaches again.
    After --homing-max homing decisions the agent turns by the estimate alone to under 5 degrees
    and then checks in, wherever it is.
  - CHECKIN when fewer than 5 steps are left (the only check-in before alignment).
  - At check-in the homing outcome and the heading error (the estimate's, against the goal's yaw)
    are printed.

    uv run source/map_agent.py --local 7
    uv run source/map_agent.py --challenge <id>
    uv run source/map_agent.py --test-local --data data/<id>   # offline check, no session

Each run is logged (--no-log to disable) to results/runs/<challenge>/<timestamp>/, in the format
eval/replay_log.py reads: images/<tick>.png and events.jsonl, a row per tick with the action,
mode, estimate (x, y, yaw, sigma), fix status and jump, VO source, waypoint and goal. The files are
written by a background thread, so a tick costs a frame copy and a queue put.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path

import caches
import cli
import cv2
import frozen_map
import geometry
import mapping
import navigator as navigator_module
import numpy as np
import planner as planner_module
from geometry import Camera, FloorMask, Pose, between, wrap
from goal import find_goal
from localiser import Localiser
from paths import ROOT
from servo import Servo
from vis_nav_sdk import Action, Agent, Observation, Result, SessionInfo, run

FLOOR_MASK_PATH = geometry.FLOOR_MASK_PATH
MOTION_NAME = "motion.json"
LINKS_NAME = "links.npz"
DEFAULT_TURN_DEG = 3.4375

HOMING_TURN_TICKS = 3
"""Most ticks of a turn in place while homing."""
GUARD_TICKS = 2
BLOCKED_GREY = 2.0
"""A FORWARD tick whose frame differs from the last by under this (mean absolute grey difference,
localiser.grey_small images) is blocked. Hosted contacts measure 0.01-1.1 (the stall in
results/runs/70594c50463a/20261207T183823 under 0.51), simulator contacts 1.1-2.2, a free tick
approaching a wall 2.5-2.9; free FORWARD ticks have a 1st percentile of about 4.0 on the clean
hosted runs (173710, 183710)."""
NOSE_ROWS = 8
NOSE_COLUMNS = 4
"""The bottom rows and centre columns of the frame that show floor unless a wall is at the nose."""
BLOCKED_TICKS = 3
BLOCKED_WINDOW = 4
"""A stall: BLOCKED_TICKS of the last BLOCKED_WINDOW FORWARD ticks blocked."""
RECOVERY_BACK_TICKS = 3
RECOVERY_TURN_DEG = 45.0
RECOVERY_SAME_M = 0.3
"""A recovery this close to an earlier one counts as a repeat."""
RECOVERY_CAP = 5
RECOVERY_WINDOW = 200
VIEW_GATE_DEG = 30.0
"""Homing believes a goal view's yaw only within this of the estimate's."""
ESTIMATE_ALIGN_DEG = 5.0
"""Without a goal view match, the estimate's yaw error must be under this to check in."""
SERVO_MIN_MATCHES = 15
"""Inliers the servo needs between the frame and a goal view (the views match only near)."""
LOW_STEPS = 5
"""CHECKIN when fewer steps than this are left."""

GOAL_VIEW_PX = 320
"""Width of each of the four goal views split from target.jpg."""


@dataclass(frozen=True)
class Config:
    """MapAgent's tuning parameters; each is a command-line flag of the same name."""

    lookahead_m: float = 0.15
    """Metres ahead on the path of the point the agent aims at."""
    turn_tol: float = 12.0
    """Degrees of heading error to the waypoint up to which the agent drives rather than turns."""
    max_turn_ticks: int = 3
    """Most ticks of a turn in place toward the waypoint."""
    forward_ticks: int = 2
    """FORWARD ticks per drive decision."""
    link_m: float = planner_module.LINK_M
    """The planner's link radius (metres) between mapped poses."""
    turn_cost: float | None = None
    """The planner's metres per radian of heading change; None: from the calibrated motion, a
    FORWARD tick's dx over a turn tick's yaw in radians (about 0.57)."""
    guard_m: float = 0.07
    """The wall guard's range: metres to the wall in the centre column."""
    near_m: float = 0.15
    """Metres from the goal at which homing starts."""
    align_deg: float = 5.0
    """Homing's yaw tolerance, degrees, when a goal view matches (else ESTIMATE_ALIGN_DEG)."""
    offset_m: float = 0.05
    """Homing's distance tolerance, metres."""
    homing_max: int = 60
    """Homing decisions before the agent turns by the estimate alone and checks in."""
    stall_recovery: bool = True
    """Recover from a stall (--no-stall-recovery turns it off)."""


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """A flag per ``Config`` field (--lookahead-m for ``lookahead_m``), its default the field's."""
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.default is True:
            parser.add_argument("--no-" + flag[2:], dest=f.name, action="store_false")
        else:
            parser.add_argument(
                flag, type=float if f.default is None else type(f.default), default=f.default
            )


def config_from(args: argparse.Namespace) -> Config:
    """The ``Config`` of the flags ``add_config_arguments`` added."""
    return Config(**{f.name: getattr(args, f.name) for f in fields(Config)})


def planner_options(config: Config, motion: dict[str, dict]) -> dict:
    """The PlaceGraph keyword arguments ``config`` sets; the turn cost from ``motion`` unless set
    (planner.TURN_COST if ``motion`` lacks FORWARD, LEFT or RIGHT)."""
    turn_cost = config.turn_cost
    if turn_cost is None:
        turn_cost = planner_module.TURN_COST
        if {"FORWARD", "LEFT", "RIGHT"} <= motion.keys():
            turns = [abs(motion[a]["dyaw"]) for a in ("LEFT", "RIGHT")]
            turn_cost = motion["FORWARD"]["dx"] / (sum(turns) / 2)
    return {
        "link_m": config.link_m,
        "turn_cost": turn_cost,
    }


class RunLog:
    """A run's frames (``images/<tick>.png``) and ``events.jsonl``, written by a thread."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        (directory / "images").mkdir(parents=True, exist_ok=True)
        self.queue: queue.SimpleQueue = queue.SimpleQueue()
        self.tick = 0
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def add(self, image: np.ndarray, row: dict) -> None:
        """Queue the frame and ``row`` (the tick's ``index`` and ``image`` are added)."""
        name = f"images/{self.tick:08d}.png"
        self.queue.put((name, image.copy(), {"index": self.tick, "image": name, **row}))
        self.tick += 1

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()

    def _write(self) -> None:
        with (self.directory / "events.jsonl").open("w") as events:
            while (item := self.queue.get()) is not None:
                name, image, row = item
                cv2.imwrite(str(self.directory / name), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                events.write(json.dumps(row) + "\n")
                events.flush()


def load_motion(root: Path, routes, camera: Camera, floor: FloorMask) -> dict[str, dict]:
    """mapping.calibrate over the exploration routes, kept in ``root/motion.json`` beside a
    "fingerprint" key (caches.MOTION), which is checked on loading and not returned."""
    path = root / MOTION_NAME
    expected = caches.fingerprint(caches.MOTION, floor)
    if path.exists():
        motion = json.loads(path.read_text())
        caches.check(path, motion.pop("fingerprint", None), expected)
        return motion
    motion = mapping.calibrate(routes, camera, floor)
    saved = {**motion, "fingerprint": expected}
    path.write_text(json.dumps(saved, default=lambda v: np.asarray(v).tolist()))
    return motion


class MapAgent(Agent):
    def __init__(
        self,
        data_dir: str | Path,
        *,
        config: Config | None = None,
        goal_override: Pose | None = None,
        rebuild: bool = False,
        solver: str = mapping.SOLVER,
        log_root: Path | None = None,
    ) -> None:
        """``config``: the tuning parameters (``Config()`` if None).
        ``goal_override``: a goal pose in the map frame, used instead of ``find_goal``.
        ``rebuild``: make the three caches (map, motion, links) again rather than load them.
        ``solver``: the pose-graph backend when the map is built (mapping.SOLVERS).
        ``log_root``: where a session's run log goes, in a timestamped folder (None: none)."""
        self.log_root = log_root
        self.config = config or Config()
        self.root = Path(data_dir)
        self.goal_override = goal_override

        self.floor = FloorMask.load(FLOOR_MASK_PATH)
        routes = mapping.load_routes(self.root)
        shape = routes[0].frames[0].shape[:2]
        size = (geometry.CAMERA["height"], geometry.CAMERA["width"])
        assert shape == size, f"exploration frames are {shape} (rows, cols), CAMERA is {size}"
        self.camera_dict = dict(geometry.CAMERA)
        self.camera = Camera(
            {**self.camera_dict, "cy": self.camera_dict["cy"] + mapping.HORIZON_SHIFT_PX}
        )
        self.timings: dict[str, float] = {}
        """Seconds of each construction stage: map, motion, planner."""
        if rebuild:
            for name in (MOTION_NAME, LINKS_NAME):
                (self.root / name).unlink(missing_ok=True)
        t = time.perf_counter()
        self.store, self.routes = frozen_map.get(
            self.root, self.camera_dict, self.floor, rebuild=rebuild, solver=solver
        )
        self.timings["map load/build"] = time.perf_counter() - t
        t = time.perf_counter()
        self.motion = load_motion(self.root, self.routes, self.camera, self.floor)
        self.timings["motion calibration"] = time.perf_counter() - t
        t = time.perf_counter()
        self.planner = planner_module.PlaceGraph(
            self.store,
            **planner_options(self.config, self.motion),
            cache_path=self.root / LINKS_NAME,
        )
        self.timings["planner"] = time.perf_counter() - t
        self.turn_rate = DEFAULT_TURN_DEG
        """Degrees one LEFT or RIGHT tick turns, until the localiser has its own medians. Not the
        exploration's calibrated turn, which is per captured frame."""
        self.reset()

    def reset(self) -> None:
        self.goal: Pose | None = None
        self.found_goal: Pose | None = None
        self.localiser: Localiser | None = None
        self.navigator: navigator_module.Navigator | None = None
        self.queue: list[str] = []
        self.last: str | None = None
        """The move taken since the previous frame (None: none)."""
        self.mode = "start"
        self.update: navigator_module.Update | None = None
        self.checkin_reason: str | None = None
        self.homing = False
        self.homing_steps = 0
        self.timed_out = False
        """Homing: --homing-max decisions made; turning by the estimate to check in."""
        self.heading_error: float | None = None
        """Degrees to turn left to the goal's yaw, by the estimate, at check-in."""
        self.phase: str | None = None
        """Homing: "approach" (drive to the goal position) or "align" (turn to its yaw); None
        before homing."""
        self.guard_events = 0
        self.tick = 0
        self.blocked: deque[bool] = deque(maxlen=BLOCKED_WINDOW)
        """Whether each of the last BLOCKED_WINDOW FORWARD ticks was blocked."""
        self.recoveries: list[tuple[int, str, bool]] = []
        """The stall recoveries: ``(tick, reason, whether it blocked the path's edge)``."""
        self.recovery_places: list[tuple[int, tuple[float, float], tuple[int, int] | None]] = []
        """Where each recovery was: its tick, estimated position and the path's edge ahead."""
        self.recovered: str | None = None
        self.recovery_blocked: bool | None = None
        """The reason of the recovery made on this tick."""
        self.replan_pending = False
        self.guarded = False
        """The wall guard fired on this tick."""
        self.view: tuple[int, float] | None = None
        """Homing: the goal view the frame matched and the yaw to view 0 it gave."""
        self.result: Result | None = None
        self.run_log: RunLog | None = None

    # -- the session

    @staticmethod
    def check_camera(camera) -> None:
        """Warn (never fail) if the session's camera differs from geometry.CAMERA."""
        if camera is None:
            return
        seen = {k: getattr(camera, k) for k in geometry.CAMERA}
        off = {k: (seen[k], v) for k, v in geometry.CAMERA.items() if seen[k] != v}
        if off:
            print(
                "WARNING: the session's camera differs from geometry.CAMERA (session, expected): "
                + ", ".join(f"{k} {a} vs {b}" for k, (a, b) in off.items()),
                flush=True,
            )

    def setup(self, info: SessionInfo) -> None:
        self.reset()
        self.check_camera(getattr(info, "camera", None))
        self.localiser = Localiser(
            self.store,
            self.camera,
            self.floor,
            motion=self.motion,
        )
        if self.goal_override is not None:
            self.goal = tuple(float(v) for v in self.goal_override)
        else:
            found = find_goal(info.targets, self.store, self.camera, self.floor, photographed=True)
            self.goal = None if found is None else (found.x, found.y, found.yaw)
            print(f"goal pose: {pose_text(found)}", flush=True)
        self.found_goal = self.goal
        if self.goal is not None:
            self.navigator = navigator_module.Navigator(
                self.planner, self.localiser, self.goal, lookahead_m=self.config.lookahead_m
            )
        self.servo = Servo(self.camera.fx, cx=self.camera.cx, min_matches=SERVO_MIN_MATCHES)
        self.goal_features = [self.servo.features(t) for t in info.targets]
        if self.log_root is not None:
            self.run_log = RunLog(self.log_root / time.strftime("%Y%m%dT%H%M%S"))
            print(f"run log: {self.run_log.directory}", flush=True)

    def finish(self, result: Result | None) -> None:
        self.result = result
        if self.run_log is not None:
            self.run_log.close()
            self.run_log = None

    def act(self, obs: Observation) -> tuple[Action, int]:
        action, repeat = self._act(obs)
        if self.run_log is not None:
            self._log(obs, action)
        return action, repeat

    def _log(self, obs: Observation, action: Action) -> None:
        e = self.update.estimate
        status = e.status or ("rejected" if e.rejected else None)
        waypoint = self.update.waypoint
        self.run_log.add(
            obs.image,
            {
                "returned_action": action.name,
                "controller_mode": self.mode,
                "recovery": self.recovered,
                "recovery_blocked_edge": self.recovery_blocked,
                "recoveries": len(self.recoveries),
                "home_phase": self.phase if self.mode == "home" else None,
                "replan": self.update.replan,
                "checkin_reason": self.checkin_reason if action == Action.CHECKIN else None,
                "estimated_pose_xyyaw_rad": [e.x, e.y, e.yaw],
                "sigma_m": e.sigma_m,
                "localization_status": status,
                "localization_jump_m": e.jump,
                "hold_confirmation": e.attempt,
                "localization_lost": e.lost,
                "vo_source": self.localiser.source,
                "estimated_waypoint_xyyaw_rad": None
                if waypoint is None
                else [float(v) for v in waypoint],
                "estimated_goal_xyyaw_rad": self.goal,
                "sdk_steps_left": obs.steps_left,
            },
        )

    def _act(self, obs: Observation) -> tuple[Action, int]:
        self.guarded = False
        self.recovered = self.recovery_blocked = None
        self.view = None
        if self.navigator is None:
            estimate = self.localiser.step(obs.image, self.last)
            self.update = navigator_module.Update(estimate, None, None, None)
        else:
            if self.replan_pending and not self.queue:
                self.navigator.path, self.replan_pending = None, False
            self.update = self.navigator.update(obs.image, self.last)
        self.tick += 1
        reason = None
        if self.mode == "guard" and self.queue:
            self.blocked.clear()
        elif self.last == "FORWARD":
            reason = self._blocked(obs.image)
            self.blocked.append(bool(reason))
        if obs.steps_left < LOW_STEPS:
            return self._checkin("low_steps")
        if (
            sum(self.blocked) >= BLOCKED_TICKS
            and self.config.stall_recovery
            and self.navigator is not None
            and not self.homing
        ):
            if sum(t > self.tick - RECOVERY_WINDOW for t, *_ in self.recoveries) < RECOVERY_CAP:
                return self._recover(obs.image, reason)
            # too many lately: only replan from scratch (the blocked edges stay blocked)
            self.recovered = "capped"
            self.blocked.clear()
            self.replan_pending, self.queue = True, []
        if self.navigator is None:
            self.mode = "search"
            return self._move("LEFT", obs)
        if not self.queue:
            self.mode, self.queue = self._decide(obs)
            if self.queue == ["CHECKIN"]:
                return self._checkin(self.checkin_reason or "homed")
        return self._move(self.queue.pop(0), obs)

    def _move(self, name: str, obs: Observation) -> tuple[Action, int]:
        """One tick of ``name``, unless the wall guard turns a FORWARD into a retreat."""
        if name == "FORWARD" and self._centre_range() < self.config.guard_m:
            self.guard_events += 1
            self.guarded = True
            self.mode, self.replan_pending = "guard", True
            self.queue = ["BACKWARD"] * (GUARD_TICKS - 1)
            name = "BACKWARD"
        self.last = name
        return getattr(Action, name), 1

    def _nose(self, image: np.ndarray) -> np.ndarray:
        """The floor mask of the frame's bottom NOSE_ROWS rows, centred, 2 x NOSE_COLUMNS wide."""
        c = image.shape[1] // 2
        return self.localiser.floor(image[-NOSE_ROWS:, c - NOSE_COLUMNS : c + NOSE_COLUMNS])

    def _blocked(self, image: np.ndarray) -> str | None:
        """Why the FORWARD tick just made was blocked: its frame barely differs from the last
        (BLOCKED_GREY), and "no_floor" if also no floor shows at the nose (a wall right there),
        else "no_motion". A wall in view alone is not a block: the robot may be moving."""
        if self.last != "FORWARD" or self.localiser.grey_diff >= BLOCKED_GREY:
            return None
        return "no_motion" if self._nose(image).any() else "no_floor"

    def _recover(self, image: np.ndarray, reason: str) -> tuple[Action, int]:
        """The stall's answer: back up, turn away from the nearer wall, and replan. The path's
        edge ahead is kept out of the plans only when this is a repeat: an earlier recovery
        within BLOCK_TICKS ticks was on that edge or within RECOVERY_SAME_M of here."""
        pose = self.update.estimate[:3]
        edge = self.navigator.edge(pose)
        repeat = any(
            self.tick - t <= navigator_module.BLOCK_TICKS
            and (edge is not None and edge == earlier or math.dist(pose[:2], xy) <= RECOVERY_SAME_M)
            for t, xy, earlier in self.recovery_places
        )
        if repeat:
            self.navigator.block(pose)
        self.recovery_places.append((self.tick, tuple(pose[:2]), edge))
        self.recoveries.append((self.tick, reason, repeat))
        self.recovered, self.recovery_blocked = reason, repeat
        self.blocked.clear()
        nose = self._nose(image)
        half = nose.shape[1] // 2
        left, right = nose[:, :half].mean(), nose[:, half:].mean()
        name = "RIGHT" if left < right else "LEFT"  # less floor: the nearer wall; away from it
        turns = max(1, round(RECOVERY_TURN_DEG / (self.localiser.turn_rate() or self.turn_rate)))
        self.mode, self.replan_pending = "guard", True
        self.queue = ["BACKWARD"] * (RECOVERY_BACK_TICKS - 1) + [name] * turns
        self.last = "BACKWARD"
        return Action.BACKWARD, 1

    def _checkin(self, reason: str) -> tuple[Action, int]:
        self.checkin_reason, self.last, self.queue = reason, None, []
        estimate = self.update.estimate
        self.heading_error = math.degrees(wrap(self.goal[2] - estimate.yaw)) if self.goal else None
        outcome = {"homed": "aligned", "homing_max": "timed out"}.get(reason, reason)
        if self.homing and reason == "low_steps":
            outcome = "out of steps"
        elif not self.homing:
            outcome = "not homing"
        error = "n/a" if self.heading_error is None else f"{self.heading_error:+.1f} deg"
        print(
            f"check-in: {reason} ({outcome}, {self.homing_steps} homing decisions), "
            f"heading error {error}"
        )
        return Action.CHECKIN, 1

    def _centre_range(self) -> float:
        """Metres to the wall in the centre column of the latest frame (inf: none in range)."""
        previous = self.localiser.previous
        if previous is None:
            return math.inf
        x, y = previous.points[len(previous.points) // 2]
        return math.inf if math.isnan(x) else math.hypot(x, y)

    # -- the decisions

    def _decide(self, obs: Observation) -> tuple[str, list[str]]:
        """``(mode, queue of single ticks)``; ["CHECKIN"] to check in."""
        estimate = self.update.estimate
        gx, gy, _ = self.goal
        if not self.homing and math.hypot(estimate.x - gx, estimate.y - gy) <= self.config.near_m:
            self.homing, self.phase = True, "approach"
            self.localiser.focus = (gx, gy)
        if self.homing:
            return "home", self._home(obs)
        waypoint = self.update.waypoint
        if waypoint is None:
            return "search", ["LEFT"]
        error = math.degrees(
            wrap(math.atan2(waypoint[1] - estimate.y, waypoint[0] - estimate.x) - estimate.yaw)
        )
        return "nav", self._steer(error)

    def _steer(self, error: float) -> list[str]:
        """Drive at a waypoint ``error`` degrees to the left, after turning to it if need be."""
        if abs(error) <= self.config.turn_tol:
            return ["FORWARD"] * self.config.forward_ticks
        return self._turn(error, self.config.max_turn_ticks)

    def _turn(self, error: float, most: int = HOMING_TURN_TICKS) -> list[str]:
        rate = self.localiser.turn_rate() or self.turn_rate
        ticks = int(np.clip(round(abs(error) / rate), 1, most))
        return ["LEFT" if error > 0 else "RIGHT"] * ticks

    def _home(self, obs: Observation) -> list[str]:
        self.homing_steps += 1
        if self.homing_steps > self.config.homing_max:
            self.timed_out = True
        if self.timed_out:
            self.phase = "align"
            yaw = math.degrees(wrap(self.goal[2] - self.update.estimate.yaw))
            if abs(yaw) < ESTIMATE_ALIGN_DEG:
                self.checkin_reason = "homing_max"
                return ["CHECKIN"]
            return self._turn(yaw)
        x, y = between(self.update.estimate[:3], self.goal)[:2]
        distance = math.hypot(x, y)
        offset_m = self.config.offset_m
        if self.phase == "approach" and distance <= offset_m:
            self.phase = "align"
        elif self.phase == "align" and distance > 2 * offset_m:
            self.phase = "approach"
        if self.phase == "approach":
            return self._approach(x, y)
        self._yaw_to_view0(obs.image)  # sets ``view``; the turn is by the estimate regardless
        yaw = math.degrees(wrap(self.goal[2] - self.update.estimate.yaw))
        # Without a view the estimate alone aligns, to ESTIMATE_ALIGN_DEG.
        align_deg = self.config.align_deg if self.view else ESTIMATE_ALIGN_DEG
        if abs(yaw) >= align_deg:
            return self._turn(yaw)
        self.checkin_reason = "homed"
        return ["CHECKIN"]

    def _approach(self, x: float, y: float) -> list[str]:
        """One tick toward the goal at ``(x, y)`` in the robot frame, front or back end first."""
        angle = math.degrees(math.atan2(y, x))
        turn_tol = self.config.turn_tol
        if abs(angle) <= turn_tol:
            return ["FORWARD"]
        if abs(angle) >= 180 - turn_tol:
            return ["BACKWARD"]
        return self._turn(angle if abs(angle) < 90 else angle - math.copysign(180.0, angle))[:1]

    def _yaw_to_view0(self, image: np.ndarray) -> float:
        """Degrees to turn left to face view 0. The estimate gives it; the goal view the frame
        matches best (SIFT, servo.py, SERVO_MIN_MATCHES inliers) overrides it, if within
        VIEW_GATE_DEG of the estimate's: look-alikes match too."""
        estimate = self.update.estimate
        error = math.degrees(wrap(self.goal[2] - estimate.yaw))
        current = self.servo.features(image)
        best = None
        for k, features in enumerate(self.goal_features):
            degrees, inliers = self.servo.offset(current, features, self.camera.cx)
            if degrees is None:
                continue
            seen = math.degrees(wrap(-math.radians(k * 90.0 + degrees)))
            if abs(wrap(math.radians(seen - error))) > math.radians(VIEW_GATE_DEG):
                continue
            if best is None or inliers > best[0]:
                best = inliers, k, seen
        if best is None:
            return error
        self.view = best[1], best[2]
        return best[2]

    # -- the viewer

    def hud(self) -> list[str]:
        if self.update is None:
            return ["map agent: starting"]
        e = self.update.estimate
        left = (
            math.nan
            if self.update.path is None
            else self.update.path.length - self.update.path.cross_track(e[:3])[1]
        )
        return [
            f"est ({e.x:.2f}, {e.y:.2f}) {math.degrees(e.yaw):.0f} deg",
            f"sigma {e.sigma_m:.2f} m{'  LOST' if e.lost else ''}",
            f"path left {left:.2f} m",
            f"mode {self.mode}",
            f"stall recoveries {len(self.recoveries)}",
        ]


def local_data_dir(args) -> Path:
    """The exploration data for ``--test-local``, never downloaded: ``--data``, else
    ``data/<challenge>`` (or the local maze, recorded offline on first use)."""
    if args.data:
        return Path(args.data)
    if args.local is not None:
        return cli.exploration_data(args, None)
    path = cli.ROOT / "data" / str(args.challenge)
    if not args.challenge or not (path / "target.jpg").exists():
        raise SystemExit(f"--test-local needs --data, or downloaded data in {path}")
    return path


def goal_views(root: Path) -> list[np.ndarray]:
    """The four goal views of ``root/target.jpg`` (side by side), GOAL_VIEW_PX wide each."""
    target = cv2.imread(str(root / "target.jpg"))
    if target is None:
        raise SystemExit(f"cannot read {root / 'target.jpg'}")
    width = target.shape[1] // 4
    views = [target[:, k * width : (k + 1) * width] for k in range(4)]
    views = [
        cv2.resize(v, (GOAL_VIEW_PX, v.shape[0])) if v.shape[1] != GOAL_VIEW_PX else v
        for v in views
    ]
    return views


def report_local(agent: MapAgent, root: Path) -> None:
    """Print what ``MapAgent`` built and what ``find_goal`` makes of ``root/target.jpg`` (four
    views side by side), touching no server and creating no session."""
    views = goal_views(root)
    t = time.perf_counter()
    found = find_goal(views, agent.store, agent.camera, agent.floor, photographed=True)
    timings = {**agent.timings, "find_goal": time.perf_counter() - t}
    print("stage wall time:")
    for name, seconds in timings.items():
        print(f"  {name}: {seconds:.2f} s")
    print("motion per action (dx m, dy m, dyaw deg):")
    for name, m in agent.motion.items():
        print(f"  {name}: {m['dx']:.4f} {m['dy']:.4f} {math.degrees(m['dyaw']):.3f}")
    print("frames per route: " + ", ".join(str(len(r.frames)) for r in agent.routes))
    print(f"goal pose: {pose_text(found)}")


def pose_text(found) -> str:
    """``find_goal``'s pose for printing ("none" if it found none)."""
    if found is None:
        return "none"
    return f"({found.x:.2f}, {found.y:.2f}) {math.degrees(found.yaw):.0f} deg"


def main(argv: list[str] | None = None) -> None:
    parser = cli.parser(__doc__)
    parser.add_argument(
        "--test-local",
        action="store_true",
        help="build or load everything offline, print timings, and exit before any server call",
    )
    parser.add_argument("--data", default=None, help="exploration data directory")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="make the map, motion and links caches again (they warn when stale)",
    )
    parser.add_argument(
        "--solver",
        choices=sorted(mapping.SOLVERS),
        default=mapping.SOLVER,
        help="pose-graph backend when the map is built (gtsam: uv sync --extra gtsam)",
    )
    parser.add_argument(
        "--no-log", action="store_true", help="do not save the run's frames and events.jsonl"
    )
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    if args.test_local:
        root = local_data_dir(args)
        report_local(
            MapAgent(root, config=config_from(args), rebuild=args.rebuild, solver=args.solver), root
        )
        return

    root = cli.exploration_data(args, args.data)
    challenge = cli.challenge(args)
    log_root = None if args.no_log else ROOT / "results" / "runs" / challenge.replace(":", "-")
    agent = MapAgent(
        root, config=config_from(args), rebuild=args.rebuild, solver=args.solver, log_root=log_root
    )
    result = run(agent, challenge, **cli.run_options(args))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
