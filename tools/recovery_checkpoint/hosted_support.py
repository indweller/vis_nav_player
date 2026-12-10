"""Fail-closed hosted identity guard and observation-only telemetry."""

import dataclasses
import json
import math
import queue
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from vis_nav_sdk import Action
from vis_nav_sdk.errors import SimError

CHALLENGE_ID = "fa948e96c322"
SERVER = "https://visual-navigation-challenge-api.ai4ce.dev"


def validate_challenge(challenge, quota):
    """Require authoritative, explicit development identity and unlimited attempts."""
    if not isinstance(challenge, dict) or not isinstance(quota, dict):
        raise SimError("Challenge metadata unavailable; declining before reservation.")
    ids = [str(challenge[k]) for k in ("id", "challenge_id") if challenge.get(k) is not None]
    if not ids or any(x != CHALLENGE_ID for x in ids):
        raise SimError("Challenge identity missing or mismatched; declining before reservation.")
    fields = [
        str(challenge[k]).lower()
        for k in ("name", "type", "kind", "phase", "category")
        if challenge.get(k) is not None
    ]
    label = " ".join(fields)
    if (
        challenge.get("is_final") is True
        or challenge.get("is_development") is False
        or "final" in label
        or not re.search(r"\b(?:development|dev)\b", label)
    ):
        raise SimError("Development challenge identity is ambiguous; declining before reservation.")
    if "attempts_allowed" not in quota or quota["attempts_allowed"] is not None:
        raise SimError(
            "Unlimited attempt policy not explicitly established; declining before reservation."
        )
    return {"id": CHALLENGE_ID, "name": str(challenge.get("name", "")), "attempts_allowed": None}


def guard_client(base):
    class GuardedClient(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._challenge_info = None
            self._validated = False
            if self.server.rstrip("/") != SERVER:
                raise SimError("Unexpected server; declining before reservation.")

        def challenge(self, challenge_id):
            if challenge_id != CHALLENGE_ID:
                raise SimError("Unexpected challenge ID.")
            self._challenge_info = super().challenge(challenge_id)
            return self._challenge_info

        def quota(self, challenge_id):
            if challenge_id != CHALLENGE_ID:
                raise SimError("Unexpected challenge ID.")
            quota = super().quota(challenge_id)
            info = validate_challenge(self._challenge_info, quota)
            self._validated = True
            print(
                f"Verified development challenge {info['id']}: {info['name']}; unlimited attempts.",
                flush=True,
            )
            return quota

        def start_session(self, challenge_id):
            if not self._validated or challenge_id != CHALLENGE_ID:
                raise SimError("Unverified challenge; declining before reservation.")
            return super().start_session(challenge_id)

    return GuardedClient


def clean(value):
    if dataclasses.is_dataclass(value):
        return clean(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (tuple, list)):
        return [clean(x) for x in value]
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class EventWriter:
    def __init__(self, directory, maxsize=128):
        self.directory = Path(directory)
        self.queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.errors = 0
        self.thread = None
        self.events = 0

    def start(self):
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def offer(self, event, image=None):
        try:
            if self.thread is None:
                self.start()
            self.queue.put_nowait((event, image))
        except Exception:
            self.dropped += 1

    def _write(self):
        try:
            images = self.directory / "images"
            images.mkdir(exist_ok=True)
            with (self.directory / "events.jsonl").open("a") as stream:
                while True:
                    item = self.queue.get()
                    if item is None:
                        return
                    event, image = item
                    try:
                        if image is not None:
                            name = f"{event['sequence']:06d}.png"
                            if not cv2.imwrite(str(images / name), image):
                                raise OSError("image write failed")
                            event["image"] = f"images/{name}"
                        stream.write(json.dumps(clean(event), allow_nan=False) + "\n")
                        stream.flush()
                        self.events += 1
                    except Exception:
                        self.errors += 1
        except Exception:
            self.errors += 1

    def finish(self):
        try:
            if self.thread is not None:
                try:
                    self.queue.put(None, timeout=2)
                except queue.Full:
                    self.errors += 1
                self.thread.join(timeout=2)
            (self.directory / "logging_status.json").write_text(
                json.dumps(
                    {
                        "events_written": self.events,
                        "dropped": self.dropped,
                        "errors": self.errors,
                        "writer_alive": bool(self.thread and self.thread.is_alive()),
                    },
                    indent=2,
                )
                + "\n"
            )
        except Exception:
            self.errors += 1


class ObservedAgent:
    """Calls the original agent first; all telemetry failures are ignored, never actions."""

    def __init__(self, agent, writer):
        self.agent = agent
        self.writer = writer
        self.viewer = None
        self.live = False
        self.sequence = 0

    def setup(self, info):
        self.agent.setup(info)
        self.live = str(info.session_id) != "preflight"
        if self.live:
            try:
                print("Hosted session connected; agent setup completed.", flush=True)
                self.writer.offer(
                    {
                        "event": "setup",
                        "challenge_id": info.challenge.get("id"),
                        "challenge_name": info.challenge.get("name"),
                        "session_id": info.session_id,
                        "max_steps": info.limits.max_steps,
                        "targets": len(info.targets),
                    }
                )
            except Exception:
                pass

    def act(self, obs):
        started = time.perf_counter()
        decision = self.agent.act(obs)
        elapsed = (time.perf_counter() - started) * 1000
        if self.live:
            try:
                update = self.agent.update
                estimate = update.estimate if update is not None else None
                raw = decision[0] if isinstance(decision, tuple) else decision
                repeats = decision[1] if isinstance(decision, tuple) else 1
                try:
                    name = Action(int(raw)).name or str(int(raw))
                except Exception:
                    name = str(int(raw))
                event = {
                    "event": "observation",
                    "sequence": self.sequence,
                    "index": obs.step,
                    "steps_left": obs.steps_left,
                    "returned_action": name,
                    "action_bits": int(raw),
                    "repeat": repeats,
                    "controller_mode": self.agent.mode,
                    "localization_status": None if estimate is None else estimate.status,
                    "estimated_pose_xyyaw_rad": None if estimate is None else list(estimate[:3]),
                    "sigma_m": None if estimate is None else estimate.sigma_m,
                    "lost": None if estimate is None else estimate.lost,
                    "jump_m": None if estimate is None else estimate.jump,
                    "rejected": None if estimate is None else estimate.rejected,
                    "layout": None if estimate is None else estimate.layout,
                    "candidate": None if estimate is None else estimate.candidate,
                    "vo_source": None
                    if self.agent.localiser is None
                    else self.agent.localiser.source,
                    "estimated_goal_xyyaw_rad": self.agent.goal,
                    "waypoint": None if update is None else update.waypoint,
                    "replan": None if update is None else update.replan,
                    "path": None
                    if update is None or not update.replan or update.path is None
                    else update.path.waypoints.copy(),
                    "wall_guard": self.agent.guarded,
                    "homing": self.agent.homing,
                    "homing_steps": self.agent.homing_steps,
                    "visual_heading": self.agent.view,
                    "heading_error_deg": getattr(self.agent, "heading_error", None),
                    "checkin_reason": self.agent.checkin_reason,
                    "act_ms": elapsed,
                    "retry_trace": getattr(self.agent.localiser, "retry_trace", None),
                    "stall_forwards": getattr(self.agent, "stall_forwards", None),
                    "recovery_count": getattr(self.agent, "stall_recoveries", None),
                    "recovery_events": getattr(self.agent, "recovery_events", [])[:],
                    "grey_diff": getattr(self.agent.localiser, "grey_diff", None),
                    "last_vo": getattr(self.agent.localiser, "last_vo", None),
                }
                self.writer.offer(event, obs.image.copy())
                self.sequence += 1
            except Exception:
                self.writer.dropped += 1
        return decision

    def finish(self, result):
        try:
            self.agent.finish(result)
        finally:
            try:
                if self.live:
                    loc = self.agent.localiser
                    summary = {
                        "result": clean(result),
                        "checkin_reason": self.agent.checkin_reason,
                        "estimated_goal": self.agent.goal,
                        "observations": self.sequence,
                        "heading_error_deg": getattr(self.agent, "heading_error", None),
                        "last_estimate": None
                        if self.agent.update is None
                        else self.agent.update.estimate,
                        "lost_events": None if loc is None else loc.lost_events,
                        "localization_counts": None if loc is None else loc.counts,
                        "wall_guard_events": self.agent.guard_events,
                        "homing_steps": self.agent.homing_steps,
                    }
                    (self.writer.directory / "completion.json").write_text(
                        json.dumps(clean(summary), indent=2) + "\n"
                    )
            except Exception:
                self.writer.errors += 1
            self.writer.finish()

    def hud(self):
        return self.agent.hud()

    def panel(self):
        return self.agent.panel()
