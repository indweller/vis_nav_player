"""Practice-challenge guard and operator controls. No network requests here."""

from __future__ import annotations

import math
import re
import sys
import threading
import time

from vis_nav_sdk.errors import SimError

CHALLENGE_ID = "fa948e96c322"
ACTUAL_CHALLENGE_ID = "8869523a7415"
SERVER = "https://visual-navigation-challenge-api.ai4ce.dev"


def validate(challenge, quota, *, require_identity=False):
    if not isinstance(challenge, dict) or not isinstance(quota, dict):
        raise SimError("Challenge or quota metadata unavailable; declining before reservation.")
    ids = [str(challenge[k]) for k in ("id", "challenge_id") if challenge.get(k) is not None]
    if require_identity and not ids:
        raise SimError("Practice challenge ID not established; declining before reservation.")
    if any(value != CHALLENGE_ID for value in ids):
        raise SimError("Conflicting challenge ID; declining before reservation.")
    label = " ".join(
        str(challenge.get(k, "")) for k in ("name", "type", "kind", "phase", "category")
    )
    if (
        challenge.get("is_final") is True
        or challenge.get("is_development") is False
        or re.search(r"\bfinal\b", label, re.I)
    ):
        raise SimError("Final or conflicting challenge metadata; declining before reservation.")
    if not (
        challenge.get("is_development") is True
        or re.search(r"\b(practice|development|dev)\b", label, re.I)
    ):
        raise SimError("Practice identity is not established; declining before reservation.")
    if "attempts_allowed" not in quota:
        policy = "unknown"
    elif quota["attempts_allowed"] is None:
        policy = "unlimited"
    else:
        raise SimError("Practice attempts are limited or ambiguous; declining before reservation.")
    # A held reservation may have been created before our monotonic cutoff anchor.
    if quota.get("reservation") is not None:
        raise SimError("Existing reservation has no safe local cutoff anchor; leave it unchanged.")
    return policy


def guarded_client(base, state, confirm_unknown, *, require_identity=False):
    class Client(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.server.rstrip("/") != SERVER:
                raise SimError("Unexpected server.")
            self.challenge_data = None
            self.verified = False

        def challenge(self, challenge_id):
            self.verified = False
            if challenge_id != CHALLENGE_ID:
                raise SimError("Unexpected challenge ID.")
            self.challenge_data = super().challenge(challenge_id)
            return self.challenge_data

        def quota(self, challenge_id):
            self.verified = False
            if challenge_id != CHALLENGE_ID:
                raise SimError("Unexpected challenge ID.")
            quota = super().quota(challenge_id)
            policy = validate(self.challenge_data, quota, require_identity=require_identity)
            if policy == "unknown" and not confirm_unknown():
                raise SimError("Unknown attempt policy declined before reservation.")
            state.attempt_policy = policy
            self.verified = True
            print(f"Practice challenge {CHALLENGE_ID}; attempt policy: {policy}.", flush=True)
            return quota

        def start_session(self, challenge_id):
            if not self.verified or challenge_id != CHALLENGE_ID:
                raise SimError("Unverified practice challenge.")
            state.reservation_started = time.monotonic()
            return super().start_session(challenge_id)

    return Client


class Operator:
    """Terminal input is collected off the SDK loop after SDK confirmation."""

    def __init__(self, display, *, clock=time.monotonic, challenge_id=CHALLENGE_ID):
        self.display, self.clock = display, clock
        self.challenge_id = challenge_id
        self.reservation_started = None
        self.cutoff = None
        self.abort_requested = False
        self.abort_reason = None
        self.attempt_policy = None
        self.locked_reason = None
        self._started = False
        self._warned_hold = None

    def setup(self, info):
        challenge = getattr(info, "challenge", None)
        if not isinstance(challenge, dict):
            self.locked_reason = "session challenge metadata unavailable"
        else:
            ids = [
                str(challenge[k]) for k in ("id", "challenge_id") if challenge.get(k) is not None
            ]
            labels = " ".join(
                str(challenge.get(k, "")) for k in ("name", "type", "kind", "phase", "category")
            )
            if self.challenge_id == ACTUAL_CHALLENGE_ID:
                if (
                    not ids
                    or any(value != self.challenge_id for value in ids)
                    or challenge.get("is_development") is True
                    or challenge.get("is_final") is False
                    or re.search(r"\b(practice|development|dev)\b", labels, re.I)
                ):
                    self.locked_reason = "session metadata conflicts with actual challenge"
            elif (
                any(value != CHALLENGE_ID for value in ids)
                or challenge.get("is_final") is True
                or challenge.get("is_development") is False
                or re.search(r"\bfinal\b", labels, re.I)
            ):
                self.locked_reason = "session metadata conflicts with practice challenge"
        allowed = getattr(info.limits, "attempts_allowed", None)
        if self.challenge_id == ACTUAL_CHALLENGE_ID and (type(allowed) is not int or allowed != 3):
            self.locked_reason = "session does not confirm the three-attempt policy"
        elif self.challenge_id != ACTUAL_CHALLENGE_ID and allowed is not None:
            self.locked_reason = "session reports a limited attempt policy"
        duration = getattr(info.limits, "session_timeout_s", None)
        if (
            self.reservation_started is not None
            and isinstance(duration, (int, float))
            and not isinstance(duration, bool)
            and math.isfinite(duration)
            and duration > 0
        ):
            self.cutoff = self.reservation_started + duration
            print(
                f"Conservative HOLD cutoff uses SDK timeout {duration:g}s "
                "from reservation request; "
                "this is not the exact server deadline.",
                flush=True,
            )
        else:
            self.cutoff = None
            print(
                "No trustworthy HOLD cutoff; no movement will be issued. Type QUIT YES to stop.",
                flush=True,
            )
        if not self._started:
            self._started = True
            threading.Thread(target=self._read, daemon=True, name="operator-console").start()
            print(
                "Terminal: RESTART to reopen the local viewer; QUIT YES to request unscored abort.",
                flush=True,
            )

    def command(self, line):
        command = " ".join(line.upper().split())
        if command == "RESTART":
            self.display.restart()
            print("Viewer restart requested; press M in the new window to rearm.", flush=True)
        elif command == "QUIT YES":
            self.abort_requested = True
            self.abort_reason = "operator_requested"
            print("Operator requested SDK abort; server outcome is not yet confirmed.", flush=True)
        elif command:
            print("Commands: RESTART or QUIT YES", flush=True)

    def _read(self):
        for line in sys.stdin:
            self.command(line)

    def hold_notice(self, reason):
        if reason != self._warned_hold:
            self._warned_hold = reason
            remaining = (
                "unknown" if self.cutoff is None else f"{max(0, self.cutoff - self.clock()):.0f}s"
            )
            print(
                f"HOLD: {reason}. RESTART viewer if needed, then explicitly press M; "
                f"QUIT YES requests abort. Conservative cutoff in {remaining}.",
                flush=True,
            )

    def reset_notice(self):
        self._warned_hold = None

    def cutoff_reached(self):
        return self.cutoff is not None and self.clock() >= self.cutoff
