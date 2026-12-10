"""Observation-only recorder for the experimental managed agent."""

from __future__ import annotations

import contextlib
import json
import time

from hosted_support import clean
from vis_nav_sdk import Action


class RecordingAgent:
    def __init__(self, managed, writer):
        self.managed, self.writer = managed, writer
        self.live = False
        self.sequence = 0
        self.previous_wait = None
        self.viewer = None

    def setup(self, info):
        self.managed.setup(info)
        self.live = str(info.session_id) != "preflight"
        self.sequence = 0
        self.previous_wait = None
        if self.live:
            with contextlib.suppress(Exception):
                self.writer.offer(
                    {
                        "event": "setup",
                        "challenge_id": info.challenge.get("id"),
                        "challenge_name": info.challenge.get("name"),
                        "session_id": str(info.session_id),
                        "attempt_policy": getattr(self.managed.operator, "attempt_policy", None),
                        "actual_uncertainty_acknowledged": getattr(
                            self.managed.operator, "uncertainty_acknowledged", None
                        ),
                        "actual_attempt_approved": getattr(
                            self.managed.operator, "actual_attempt_approved", None
                        ),
                        "sdk_session_timeout_s": getattr(info.limits, "session_timeout_s", None),
                        "conservative_cutoff_monotonic": getattr(
                            self.managed.operator, "cutoff", None
                        ),
                    }
                )

    def act(self, obs):
        started = time.perf_counter()
        decision = self.managed.act(obs)
        elapsed = (time.perf_counter() - started) * 1000
        if not self.live:
            return decision
        a, arb = self.managed.agent, self.managed.arbiter
        try:
            action, repeat = decision
            wait = repeat == 0 and action == Action.IDLE
            wait_key = (obs.step, arb.mode, arb.hold_reason)
            if wait and self.previous_wait == wait_key:
                return decision
            self.previous_wait = wait_key if wait else None
            update = a.update
            estimate = None if update is None else update.estimate
            path = None if update is None else update.path
            event = {
                "event": "observation",
                "sequence": self.sequence,
                "monotonic_s": time.monotonic(),
                "index": obs.step,
                "steps_left": obs.steps_left,
                "returned_action": Action(int(action)).name,
                "last_acknowledged_action": getattr(self.managed, "last_acknowledged", None),
                "repeat": repeat,
                "operator_mode": arb.mode,
                "hold_reason": arb.hold_reason,
                "controller_mode": a.mode,
                "estimated_pose_xyyaw_rad": None if estimate is None else list(estimate[:3]),
                "sigma_m": getattr(estimate, "sigma_m", None),
                "lost": getattr(estimate, "lost", None),
                "localization_status": getattr(estimate, "status", None),
                "jump_m": getattr(estimate, "jump", None),
                "rejected": getattr(estimate, "rejected", None),
                "estimated_goal_xyyaw_rad": a.goal,
                "waypoint": None if update is None else update.waypoint,
                "replan": None if update is None else update.replan,
                "path": None
                if update is None or not update.replan or path is None
                else path.waypoints.copy(),
                "wall_guard": a.guarded,
                "stall_forwards": a.stall_forwards,
                "recovery_count": a.stall_recoveries,
                "recovery_events": a.recovery_events[:],
                "vo_source": getattr(a.localiser, "source", None),
                "last_vo": getattr(a.localiser, "last_vo", None),
                "checkin_reason": a.checkin_reason,
                "act_ms": elapsed,
            }
            self.writer.offer(event, obs.image.copy())
            self.sequence += 1
        except Exception:
            with contextlib.suppress(Exception):
                self.writer.dropped += 1
        return decision

    def finish(self, result):
        try:
            self.managed.finish(result)
        finally:
            with contextlib.suppress(Exception):
                if self.live:
                    a = self.managed.agent
                    data = {
                        "result": clean(result),
                        "checkin_reason": a.checkin_reason,
                        "estimated_goal": a.goal,
                        "records": self.sequence,
                        "operator_history": self.managed.arbiter.history,
                        "abort_request": None
                        if self.managed.operator is None
                        else self.managed.operator.abort_reason,
                        "abort_outcome": None
                        if self.managed.operator is None
                        or not self.managed.operator.abort_requested
                        else "requested; server outcome unconfirmed",
                    }
                    (self.writer.directory / "completion.json").write_text(
                        json.dumps(clean(data), indent=2) + "\n"
                    )
                self.writer.finish()

    def hud(self):
        return self.managed.hud()

    def panel(self):
        return self.managed.panel()
