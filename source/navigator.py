"""
The planner on the localiser's estimate, without ground truth: keeps a path from the estimated
pose to the goal and says where to head next. No controller: it only reports the path and the
next waypoint.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from localiser import Estimate, Localiser
from planner import Path, PlaceGraph, Pose

REPLAN_M = 0.15
"""Replan when the estimate is this far from the path."""
JUMP_M = 0.1
"""Replan when a fix moves the estimate this far."""
REPLAN_EVERY = 200
BLOCK_TICKS = 300
"""Ticks a blocked path edge stays out of the plans."""
LOOKAHEAD_M = 0.1
"""The default ``lookahead_m``."""
OPENING_M = 0.05
"""The first path node at least this far from the start is the target until the estimate is
within this distance of it."""


class Update(NamedTuple):
    estimate: Estimate
    path: Path | None
    replan: str | None
    """Why a new path was made this tick: "initial", "cross_track", "jump" or "periodic"."""
    waypoint: Pose | None
    """The first waypoint at least ``lookahead_m`` ahead along the path."""


class Navigator:
    def __init__(
        self,
        planner: PlaceGraph,
        localiser: Localiser,
        goal_pose: Pose,
        *,
        replan_m: float = REPLAN_M,
        replan_every: int = REPLAN_EVERY,
        jump_m: float = JUMP_M,
        lookahead_m: float = LOOKAHEAD_M,
    ) -> None:
        self.planner, self.localiser, self.goal = planner, localiser, goal_pose
        self.replan_m, self.replan_every, self.jump_m = replan_m, replan_every, jump_m
        self.lookahead_m = lookahead_m
        self.path: Path | None = None
        self.since_plan = 0
        self.ticks = 0
        self.opening: Pose | None = None
        """The first path node at least ``OPENING_M`` from the start, until the estimate has been
        within ``OPENING_M`` of it (then None, for good)."""
        self.opening_set = False
        self.blocked: dict[tuple[int, int], int] = {}
        """Path edges (node id pairs) to avoid, by the tick they stop being avoided."""

    def edge(self, pose: Pose) -> tuple[int, int] | None:
        """The path's edge ahead of ``pose`` as a sorted node pair (None: under two nodes)."""
        path = self.path
        if path is None or len(path.nodes) < 2:
            return None
        passed = int(np.searchsorted(path.arc, path.cross_track(pose)[1], side="right")) - 1
        k = min(max(passed, 1), len(path.nodes) - 1)
        return (min(path.nodes[k - 1], path.nodes[k]), max(path.nodes[k - 1], path.nodes[k]))

    def block(self, pose: Pose, ticks: int = BLOCK_TICKS) -> tuple[int, int] | None:
        """Keep the path's edge ahead of ``pose`` out of the plans for ``ticks`` ticks, and return
        it (None: the path has under two nodes)."""
        edge = self.edge(pose)
        if edge is not None:
            self.blocked[edge] = self.ticks + ticks
        return edge

    def update(
        self, frame: np.ndarray, action: str | None, estimate: Estimate | None = None
    ) -> Update:
        """Localise on ``frame`` (or take ``estimate``, the localiser's step on it, already made
        for another navigator), replan if need be, and say where to go."""
        if estimate is None:
            estimate = self.localiser.step(frame, action)
        pose = estimate[:3]
        self.since_plan += 1
        self.ticks += 1
        reason = None
        if self.path is None:
            reason = "initial"
        elif self.path.cross_track(pose)[0] > self.replan_m:
            reason = "cross_track"
        elif estimate.jump > self.jump_m:
            reason = "jump"
        elif self.since_plan >= self.replan_every:
            reason = "periodic"
        if reason is not None:
            avoid = [edge for edge, until in self.blocked.items() if until > self.ticks]
            planned = self.planner.plan(pose, self.goal, avoid) if avoid else None
            planned = planned or self.planner.plan(pose, self.goal)
            if planned is None:
                reason = None
            else:
                self.path, self.since_plan = planned, 0
        waypoint = None
        if self.path is not None:
            if not self.opening_set:
                self.opening_set = True
                nodes = self.path.waypoints[1:-1]
                far = np.flatnonzero(
                    np.hypot(*(nodes[:, :2] - self.path.waypoints[0, :2]).T) >= OPENING_M
                )
                if len(far):
                    self.opening = tuple(float(v) for v in nodes[far[0]])
            if (
                self.opening is not None
                and math.hypot(*np.subtract(pose[:2], self.opening[:2])) <= OPENING_M
            ):
                self.opening = None
            waypoint = self.opening or self.path.waypoint_after(
                self.path.cross_track(pose)[1], self.lookahead_m
            )
        return Update(estimate, self.path, reason, waypoint)
