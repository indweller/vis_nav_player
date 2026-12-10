"""
Navigation on the ORB-SLAM3 map: localise every frame, follow a path over the keyframes to the
goal, home in on it and check in.

    uv run source/orbslam_nav/agent.py --local 10
    uv run source/orbslam_nav/agent.py --challenge <id> --data <exploration data>
    uv run source/orbslam_nav/agent.py --test-local --data data/eval/dev_like/10-c1
    uv run source/orbslam_nav/agent.py --local 10 --nav-mapping --goal-method reloc

The exploration data needs its atlas (build_map.py; made here when missing). At setup the goal is
``goal.find_goal`` on the four target views (--goal-method). One tick per action, the localiser
fed every frame (--nav-mapping: in mapping mode, which keeps the loaded map when lost):
  - not localised yet, or no goal: turn LEFT (search);
  - lost after being localised: the pose is the last one advanced by each action's nominal motion
    (dead reckoning), the path followed as ever, the localiser relocalising every frame;
  - the path (planner.py) is followed toward the point LOOKAHEAD_M ahead on it: FORWARD when the
    heading error is within TURN_TOL_DEG, else a turn toward it;
  - the path is planned again after a relocalisation (frames lost, then localised), when the
    estimate is further than CROSS_TRACK_M from the path, and every REPLAN_TICKS ticks;
  - homing, once within NEAR_M of the goal (until it is 2 x NEAR_M away): drive to the goal's
    position a tick at a time; within ARRIVE_M of it turn to the goal's yaw; CHECKIN when the yaw is
    within ALIGN_DEG and the frame localised (lost: turn LEFT, and align again, until it does);
  - a FORWARD with the wall nearer than WALL_M ahead (known depth under it in most of the
    WALL_COLUMNS centre columns, just below the horizon; unknown depth is not near) is BACKWARD for
    WALL_BACK_TICKS ticks, and the path is planned again (a guard event, kept in ``guards``);
  - lost (after being localised): BACKWARD for LOSS_BACK_TICKS ticks, then turn LEFT in place, up
    to a full turn, until localised; the pose is dead-reckoned meanwhile. Localised for
    CONFIRM_FRAMES frames in a row (still turning), the path is followed again, planned afresh.
    A full turn without it ends the recovery: the path is followed by dead reckoning;
  - stalled (BLOCKED_TICKS of the last BLOCKED_WINDOW FORWARD ticks left the frame as it was):
    BACKWARD for BACK_TICKS ticks, and the keyframes where the robot pushed (BLOCK_RADIUS_M around
    the point STALL_AHEAD_M ahead of it) stay out of the plans for BLOCK_TICKS ticks;
  - the nudge when lost at the goal is made at most NUDGES times in a loss, then CHECKIN anyway;
  - CHECKIN when fewer than LOW_STEPS steps are left.
"""

from __future__ import annotations

import math
import resource
import time
from collections import deque
from pathlib import Path

import cli
import cv2
import numpy as np
from geometry import CAMERA, wrap
from orbslam_nav.build_map import atlas_path, build, built
from orbslam_nav.goal import METHODS, Goal, find_goal
from orbslam_nav.localiser import Localiser
from orbslam_nav.planner import Planner
from vis_nav_sdk import Action, Agent, Observation, Result, SessionInfo, run

LOOKAHEAD_M = 0.2
TURN_TOL_DEG = 15.0
"""A FORWARD needs the heading error at most this."""
CROSS_TRACK_M = 0.4
REPLAN_TICKS = 150
NEAR_M = 0.3
ARRIVE_M = 0.08
ALIGN_DEG = 5.0
HOMING_TURN_TOL_DEG = 20.0
LOW_STEPS = 5
BLOCKED_GREY = 2.0
"""A FORWARD tick whose frame differs from the last by less than this (mean grey level) was
blocked."""
BLOCKED_TICKS, BLOCKED_WINDOW = 3, 4
BACK_TICKS = 3
WALL_M = 0.15
WALL_BACK_TICKS = 2
WALL_COLUMNS = 20
"""Columns each side of the image centre."""
LOSS_BACK_TICKS = 2
TURN_DEG = 3.4
"""What a LEFT or RIGHT turns the robot."""
CONFIRM_FRAMES = 3
NUDGES = 10
STALL_AHEAD_M, BLOCK_RADIUS_M = 0.1, 0.12
BLOCK_TICKS = 300


class OrbAgent(Agent):
    def __init__(
        self, data: str | Path, nav_mapping: bool = False, goal_method: str = "frames"
    ) -> None:
        self.data = Path(data)
        self.nav_mapping = nav_mapping
        self.goal_method = goal_method
        self.planner = Planner(self.data)
        self.localiser: Localiser | None = None
        self.goal: Goal | None = None
        self.result: Result | None = None
        self.checkin_reason: str | None = None
        self.reset()

    def reset(self) -> None:
        self.last: str | None = None
        """The move taken since the previous frame."""
        self.pose: tuple[float, float, float] | None = None
        self.path: np.ndarray | None = None
        self.progress = 0
        """The path's index nearest the robot."""
        self.replan_at = 0
        self.lost_run = 0
        """Frames in a row the localiser did not localise."""
        self.lost_frames = 0
        self.tick = 0
        self.plans = 0
        self.homing = False
        self.aligning = False
        self.checkin_reason = None
        self.queue: list[str] = []
        self.grey: np.ndarray | None = None
        self.blocked: deque[bool] = deque(maxlen=BLOCKED_WINDOW)
        self.avoid: dict[int, int] = {}
        """Keyframes kept out of the plans, by the tick they are allowed again."""
        self.stalls = 0
        self.recovery: str | None = None
        """The loss recovery's phase: "back", "turn", "confirm"; None when not recovering."""
        self.recovery_ticks = 0
        self.ok_run = 0
        """Frames in a row the localiser localised."""
        self.gave_up = False
        """A full turn did not localise: no recovery until it does."""
        self.nudges = 0
        self.mode = ""
        """What this tick is: search, recover, stall, guard, follow, homing, nudge, checkin."""
        self.queue_mode = "stall"
        self.guards: list[dict] = []
        """A row per guard event: the tick and the pose."""
        self.ticks: list[dict] = []
        """A row per tick: the mode, the plan's length, the distance to the goal by the estimate,
        whether the frame localised and the action that led to it."""
        self.losses: list[dict] = []
        """A row per loss: the tick, the action taken, the points tracked before it, the ticks
        until the localiser localised again (None: never), the pose held when it did not."""

    # -- the session

    def setup(self, info: SessionInfo) -> None:
        self.reset()
        self.goal = self.find_goal(info.targets)
        print(f"goal pose: {pose_text(self.goal)}", flush=True)
        self.localiser = self.open_localiser()

    def find_goal(self, targets: list[np.ndarray]) -> Goal | None:
        return find_goal(self.data, targets, self.goal_method)

    def open_localiser(self) -> Localiser:
        return Localiser(self.data, flags={"Tracking.LogGeometry": 1}, mapping=self.nav_mapping)

    def finish(self, result: Result | None) -> None:
        self.result = result
        if self.localiser is not None:
            self.localiser.close()
            self.localiser = None

    def act(self, obs: Observation) -> tuple[Action, int]:
        arrived = self.last
        action = self.decide(obs)
        goal = None if self.goal is None else (self.goal.x, self.goal.y)
        self.ticks.append(
            {
                "tick": self.tick,
                "mode": self.mode,
                "plan_len": 0 if self.path is None else len(self.path),
                "dist_est": (
                    math.nan
                    if self.pose is None or goal is None
                    else math.hypot(self.pose[0] - goal[0], self.pose[1] - goal[1])
                ),
                "ok": int(self.lost_run == 0),
                "action": arrived,
                **self.tick_context(),
            }
        )
        return action

    def decide(self, obs: Observation) -> tuple[Action, int]:
        self.pose, ok = self.localiser.step(obs.image, self.last)
        self.tick += 1
        replan = False
        self.ok_run = self.ok_run + 1 if ok else 0
        if ok:
            self.nudges, self.gave_up = 0, False
            replan = self.lost_run > 0
            if replan:
                self.losses[-1]["recovered_ticks"] = self.lost_run
            self.lost_run = 0
        else:
            if self.lost_run == 0 and self.pose is not None:
                self.losses.append(
                    {
                        "tick": self.tick,
                        "action": self.last,
                        "tracked": self.localiser.tracked,
                        "recovered_ticks": None,
                        **self.loss_context(),
                    }
                )
            self.lost_run += 1
            self.lost_frames += 1
        grey = cv2.cvtColor(obs.image, cv2.COLOR_BGR2GRAY)
        if self.last == "FORWARD" and self.grey is not None:
            self.blocked.append(float(cv2.absdiff(grey, self.grey).mean()) < BLOCKED_GREY)
        self.grey = grey
        if obs.steps_left < LOW_STEPS:
            return self.checkin("low_steps")
        if self.pose is None or self.goal is None:
            self.queue, self.mode = [], "search"
            return self.move("LEFT")
        action = self.recover(ok)
        if action:
            self.mode = "recover"
            return self.move(action)
        if sum(self.blocked) >= BLOCKED_TICKS and not self.homing:
            self.stall()
        if self.queue:
            self.mode = self.queue_mode
            return self.move(self.queue.pop(0))
        goal = np.array([self.goal.x, self.goal.y])
        distance = float(np.hypot(*(goal - self.pose[:2])))
        self.homing = distance <= NEAR_M or (self.homing and distance <= 2 * NEAR_M)
        if self.homing:
            self.mode = "homing"
            return self.home(distance)
        if (
            self.path is None
            or replan
            or self.tick >= self.replan_at
            or self.cross_track() > CROSS_TRACK_M
        ):
            self.plan(goal)
        self.mode = "follow"
        return self.move(self.follow())

    def loss_context(self) -> dict:
        """More to log with a loss (the evaluation adds what only the simulator knows)."""
        return {}

    def tick_context(self) -> dict:
        """More to log with every tick (likewise)."""
        return {}

    # -- moves

    def recover(self, ok: bool) -> str | None:
        """The loss recovery's move (see the module doc); None when not recovering."""
        if self.recovery is None:
            if ok or self.gave_up:
                return None
            self.recovery, self.recovery_ticks, self.queue, self.path = "back", 0, [], None
        if self.recovery == "back" and ok:
            self.recovery = "confirm"
        elif self.recovery == "back":
            self.recovery_ticks += 1
            if self.recovery_ticks <= LOSS_BACK_TICKS:
                return "BACKWARD"
            self.recovery, self.recovery_ticks = "turn", 0
        if self.recovery == "turn" and ok:
            self.recovery = "confirm"
        if self.recovery == "confirm" and not ok:
            self.recovery = "turn"
        if self.recovery == "confirm":
            if self.ok_run >= CONFIRM_FRAMES:
                self.recovery = None
                return None
            return "LEFT"
        if self.recovery_ticks * TURN_DEG >= 360.0:
            self.recovery, self.gave_up = None, True
            return None
        self.recovery_ticks += 1
        return "LEFT"

    def guard(self) -> None:
        """A guard event: logged."""
        x, y, _ = self.pose
        self.guards.append({"tick": self.tick, "x": x, "y": y})

    def wall_ahead(self) -> bool:
        """Whether the known depth is under WALL_M in most of the centre columns."""
        return wall_near(self.localiser.depth)

    def move(self, name: str) -> tuple[Action, int]:
        if name == "FORWARD" and self.wall_ahead():
            self.guard()
            name, self.queue, self.path = "BACKWARD", ["BACKWARD"] * (WALL_BACK_TICKS - 1), None
            self.mode = self.queue_mode = "guard"
        self.last = name
        return getattr(Action, name), 1

    def checkin(self, reason: str) -> tuple[Action, int]:
        self.checkin_reason, self.last, self.mode = reason, None, "checkin"
        if self.pose is not None and self.goal is not None:
            error = math.degrees(wrap(self.goal.yaw - self.pose[2]))
            print(f"check-in: {reason}, heading error {error:+.1f} deg", flush=True)
        return Action.CHECKIN, 1

    def stall(self) -> None:
        """Back off, and keep the keyframes ahead out of the plans for a while."""
        x, y, yaw = self.pose
        ahead = np.array([x + STALL_AHEAD_M * math.cos(yaw), y + STALL_AHEAD_M * math.sin(yaw)])
        for node in self.planner.tree.query_ball_point(ahead, BLOCK_RADIUS_M):
            self.avoid[node] = self.tick + BLOCK_TICKS
        self.blocked.clear()
        self.queue, self.queue_mode = ["BACKWARD"] * BACK_TICKS, "stall"
        self.path = None
        self.stalls += 1

    def turn(self, error: float) -> str:
        return "LEFT" if error > 0 else "RIGHT"

    # -- following the path

    def plan(self, goal: np.ndarray) -> None:
        self.avoid = {n: t for n, t in self.avoid.items() if t > self.tick}
        nodes = self.planner.plan(self.pose, goal, self.avoid)
        self.path = None if nodes is None else np.vstack([nodes, goal])
        self.progress, self.plans = 0, self.plans + 1
        self.replan_at = self.tick + REPLAN_TICKS

    def cross_track(self) -> float:
        """Metres from the robot to the path's segments around its progress."""
        if self.path is None:
            return 0.0
        p = np.array(self.pose[:2])
        a = self.path[max(self.progress - 1, 0) : self.progress + 20]
        if len(a) < 2:
            return float(np.hypot(*(a[0] - p)))
        start, d = a[:-1], np.diff(a, axis=0)
        length2 = np.maximum((d**2).sum(axis=1), 1e-12)
        t = np.clip(((p - start) * d).sum(axis=1) / length2, 0.0, 1.0)
        return float(np.hypot(*(p - (start + t[:, None] * d)).T).min())

    def follow(self) -> str:
        """The move toward the lookahead point of the path (the goal, with no path)."""
        x, y, yaw = self.pose
        if self.path is None:
            target = np.array([self.goal.x, self.goal.y])
        else:
            window = self.path[self.progress : self.progress + 40]
            self.progress += int(np.argmin(np.hypot(*(window - [x, y]).T)))
            ahead = self.path[self.progress :]
            along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ahead, axis=0).T))])
            target = ahead[min(int(np.searchsorted(along, LOOKAHEAD_M)), len(ahead) - 1)]
        error = wrap(math.atan2(target[1] - y, target[0] - x) - yaw)
        return "FORWARD" if abs(math.degrees(error)) <= TURN_TOL_DEG else self.turn(error)

    # -- homing

    def home(self, distance: float) -> tuple[Action, int]:
        x, y, yaw = self.pose
        if distance <= ARRIVE_M or (self.aligning and distance <= 1.5 * ARRIVE_M):
            self.aligning = True
            error = wrap(self.goal.yaw - yaw)
            if abs(math.degrees(error)) <= ALIGN_DEG:
                if self.lost_run and self.nudges < NUDGES:
                    # a dead-reckoned pose is no ground for a check-in: nudge, relocalise
                    self.nudges += 1
                    self.mode = "nudge"
                    return self.move("LEFT")
                return self.checkin("homed")
            return self.move(self.turn(error))
        self.aligning = False
        error = wrap(math.atan2(self.goal.y - y, self.goal.x - x) - yaw)
        if abs(math.degrees(error)) <= HOMING_TURN_TOL_DEG:
            return self.move("FORWARD")
        return self.move(self.turn(error))


def wall_near(depth: np.ndarray) -> bool:
    """Whether the depth image is known and under WALL_M in most of its WALL_COLUMNS centre columns
    (just below the horizon)."""
    row, cx = int(CAMERA["cy"]) + 2, int(CAMERA["cx"])
    ahead = depth[row, cx - WALL_COLUMNS : cx + WALL_COLUMNS + 1]
    return int(((ahead > 0) & (ahead < WALL_M)).sum()) > len(ahead) / 2


def pose_text(found: Goal | None) -> str:
    if found is None:
        return "none"
    return (
        f"({found.x:.2f}, {found.y:.2f}) {math.degrees(found.yaw):.0f} deg "
        f"(view {found.k}, {found.inliers} inliers; {found.source}, views {list(found.group)})"
    )


def ensure_map(data: Path) -> None:
    """The atlas of ``data``, made first when it is not there."""
    if not built(data):
        print(f"{atlas_path(data)}.osa is missing: mapping {data} first", flush=True)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        build(data)


def local_data_dir(args) -> Path:
    """The exploration data for ``--test-local``, never downloaded: ``--data``, else the local
    maze (recorded on first use)."""
    if args.data:
        return Path(args.data)
    if args.local is not None:
        return cli.exploration_data(args, None)
    raise SystemExit("--test-local needs --data or --local")


def goal_views(data: Path) -> list[np.ndarray]:
    """The four goal views of ``data/target.jpg`` (side by side)."""
    target = cv2.imread(str(data / "target.jpg"))
    if target is None:
        raise SystemExit(f"cannot read {data / 'target.jpg'}")
    return np.split(target, 4, axis=1)


def main() -> None:
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    parser.add_argument(
        "--nav-mapping",
        action="store_true",
        help="localise in mapping mode on the loaded atlas: lost, keep the map and relocalise",
    )
    parser.add_argument(
        "--goal-method",
        choices=METHODS,
        default="frames",
        help="frames: PnP against retrieved exploration frames; reloc: relocalise the photos",
    )
    parser.add_argument(
        "--test-local",
        action="store_true",
        help="load the atlas, find the goal and print it: no session, no server",
    )
    args = parser.parse_args()
    if args.test_local:
        data = local_data_dir(args)
        ensure_map(data)
        started = time.perf_counter()
        agent = OrbAgent(data, args.nav_mapping, args.goal_method)
        print(f"planner: {len(agent.planner.xy)} keyframes, {time.perf_counter() - started:.1f} s")
        started = time.perf_counter()
        found = find_goal(data, goal_views(data), args.goal_method)
        print(f"goal pose: {pose_text(found)} ({time.perf_counter() - started:.1f} s)")
        return
    data = cli.exploration_data(args, args.data)
    ensure_map(data)
    result = run(
        OrbAgent(data, args.nav_mapping, args.goal_method),
        cli.challenge(args),
        **cli.run_options(args),
    )
    print(f"result: {result}")


if __name__ == "__main__":
    main()
