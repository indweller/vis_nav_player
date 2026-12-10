"""Actual-challenge attempt guard and live safety checks; no network calls of its own."""

from __future__ import annotations

import math
import re
import time

from managed_agent import ManagedAgent
from recording import RecordingAgent
from safety import ACTUAL_CHALLENGE_ID, SERVER
from vis_nav_sdk.errors import SimError

WARNING = (
    "Actual challenge 8869523a7415: the offline goal at (6.365, 4.387) m has 62 "
    "inliers and layout 0.747; a competing candidate at (4.679, 0.298) m, 4.42 m away, "
    "has 69 inliers and layout 0.411. "
    "40 of 118 route segments cross occupied cells; all are consecutive exploration "
    "edges. The hit-only grid cannot establish whether these are physical collisions. "
    "The wrong goal or an obstructed route could cost an attempt."
)


def validate_actual(challenge, quota):
    if not isinstance(challenge, dict) or not isinstance(quota, dict):
        raise SimError("Actual challenge or quota metadata unavailable")
    ids = [str(challenge[k]) for k in ("id", "challenge_id") if challenge.get(k) is not None]
    labels = " ".join(
        str(challenge.get(k, "")) for k in ("name", "type", "kind", "phase", "category")
    )
    if (
        not ids
        or any(x != ACTUAL_CHALLENGE_ID for x in ids)
        or challenge.get("is_development") is True
        or challenge.get("is_final") is False
        or re.search(r"\b(practice|development|dev)\b", labels, re.I)
    ):
        raise SimError("Actual challenge identity is missing or conflicting")
    allowed = quota.get("attempts_allowed")
    used = quota.get("attempts_used")
    if type(allowed) is not int or allowed != 3:
        raise SimError(
            "Actual restricted three-attempt policy not established; limit unknown or conflicting"
        )
    if type(used) is not int or used < 0:
        raise SimError("Attempts used and remaining unknown; SDK requires an authoritative count")
    if used >= allowed:
        raise SimError("No actual challenge attempts remain")
    if quota.get("reservation") is not None:
        raise SimError("Existing actual challenge reservation will not be replaced")
    if quota.get("blocked"):
        raise SimError("Server reports the actual challenge is blocked")
    return used, allowed, allowed - used


def guarded_actual_client(base, state, acknowledge, approve):
    class Client(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.server.rstrip("/") != SERVER:
                raise SimError("Unexpected server")
            self.challenge_data = None
            self.verified = False

        def challenge(self, challenge_id):
            self.verified = False
            if challenge_id != ACTUAL_CHALLENGE_ID:
                raise SimError("Wrong challenge ID")
            self.challenge_data = super().challenge(challenge_id)
            return self.challenge_data

        def quota(self, challenge_id):
            self.verified = False
            if challenge_id != ACTUAL_CHALLENGE_ID:
                raise SimError("Wrong challenge ID")
            quota = super().quota(challenge_id)
            used, allowed, remaining = validate_actual(self.challenge_data, quota)
            print(
                f"RESTRICTED ACTUAL CHALLENGE {ACTUAL_CHALLENGE_ID}: "
                f"limit {allowed}, used {used}, remaining {remaining}.",
                flush=True,
            )
            print(WARNING, flush=True)
            if not acknowledge():
                raise SimError("Actual-map uncertainty acknowledgment declined")
            state.uncertainty_acknowledged = True
            state.attempt_policy = f"restricted:{allowed};used:{used};remaining:{remaining}"
            self.verified = True
            return quota

        def start_session(self, challenge_id):
            if not self.verified or challenge_id != ACTUAL_CHALLENGE_ID:
                raise SimError("Actual challenge not verified")
            self.verified = False
            if not approve():
                raise SimError("Explicit actual-challenge attempt approval declined")
            state.actual_attempt_approved = True
            state.reservation_started = time.monotonic()
            return super().start_session(challenge_id)

    return Client


class ActualManagedAgent(ManagedAgent):
    """Keep Recovery C unchanged; fail into HOLD on live target or logger failure."""

    def __init__(self, agent, display, dashboard, operator, writer):
        super().__init__(agent, display, dashboard, operator)
        self.writer = writer

    def setup(self, info):
        try:
            super().setup(info)
        except Exception as error:
            self.live = str(getattr(info, "session_id", "")) != "preflight"
            if not self.live:
                raise
            self.operator.locked_reason = (
                f"actual session initialization failed: {type(error).__name__}"
            )
            print(
                "HOLD:", self.operator.locked_reason, "— an abort consumes an attempt.", flush=True
            )
            return
        if not self.live:
            return
        try:
            import geometry

            camera = info.camera
            if any(getattr(camera, k, None) != value for k, value in geometry.CAMERA.items()):
                self.operator.locked_reason = "actual session camera differs from the map"
            elif len(info.targets) != 4:
                self.operator.locked_reason = "actual session does not contain four target views"
            else:
                goal = self.agent.goal
                grid = self.agent.store.grid
                if goal is None or len(goal) != 3 or not all(math.isfinite(v) for v in goal):
                    self.operator.locked_reason = "actual live target could not be localized"
                elif not (
                    grid.origin[0] <= goal[0] < grid.origin[0] + grid.log_odds.shape[1] * grid.res
                    and grid.origin[1]
                    <= goal[1]
                    < grid.origin[1] + grid.log_odds.shape[0] * grid.res
                ):
                    self.operator.locked_reason = "actual live goal is outside map bounds"
                elif self.agent.planner.plan((0.0, 0.0, 0.0), goal) is None:
                    self.operator.locked_reason = "actual live goal is disconnected from the start"
        except Exception as error:
            self.operator.locked_reason = f"actual target validation failed: {type(error).__name__}"
        if self.operator.locked_reason:
            print(
                "HOLD:",
                self.operator.locked_reason,
                "— actual session already connected; an abort consumes an attempt.",
                flush=True,
            )

    def act(self, obs):
        if self.live and (
            self.writer.errors
            or self.writer.dropped
            or self.writer.thread is None
            or not self.writer.thread.is_alive()
        ):
            self.operator.locked_reason = "telemetry logging failed; movement is held"
        return super().act(obs)


class ActualRecordingAgent(RecordingAgent):
    """Suppress an action if the recorder reports failure before it is returned to the SDK."""

    def act(self, obs):
        decision = super().act(obs)
        if (
            self.live
            and (self.writer.errors or self.writer.dropped)
            and not self.managed.operator.abort_requested
        ):
            self.managed.operator.locked_reason = "telemetry logging failed; movement is held"
            self.managed.arbiter.transport_uncertain = True
            return self.managed.arbiter._hold(self.managed.operator.locked_reason)
        return decision
