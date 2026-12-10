"""Exercise real actual-map agent through a fake SDK session; no network or simulator."""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import cv2
import geometry
import map_agent
import vis_nav_sdk.agent as sdk_agent
import vis_nav_sdk.reservations as reservations
import vis_nav_sdk.rest as rest
import vis_nav_sdk.session as sdk_session
from actual_guard import ActualManagedAgent, ActualRecordingAgent, guarded_actual_client
from actual_run import CHALLENGE_ID, load_agent
from hosted_support import EventWriter
from safety import SERVER, Operator
from vis_nav_sdk import Action
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="verified actual offline-preflight run"
    )
    args = parser.parse_args()
    run = args.run.resolve()
    meta = json.loads((run / "run_manifest.json").read_text())
    if (
        meta.get("challenge_id") != CHALLENGE_ID
        or meta.get("challenge") != "actual"
        or meta.get("map") != "gtsam"
    ):
        raise SystemExit("Not a verified actual-map offline preflight")
    data = run / "data"
    print("Loading real actual map for a socket-blocked fake SDK session...", flush=True)
    agent = load_agent(data)
    targets = map_agent.goal_views(data)
    frames = [cv2.imread(str(data / "traj_0" / f"{i}.jpg")) for i in range(8)]
    if len(targets) != 4 or any(x is None for x in frames):
        raise RuntimeError("Actual recorded frames or targets unavailable")
    actions = []
    info = NS(
        session_id="fake-actual",
        challenge={"id": CHALLENGE_ID, "name": "Final"},
        limits=NS(max_repeat=1, session_timeout_s=600, attempts_allowed=3, attempts_used=0),
        camera=NS(**geometry.CAMERA),
        targets=targets,
    )

    class Client:
        server = SERVER

        def __init__(self, *_a, **_kw):
            self.api_key = "offline-fake"

        def challenge(self, c):
            return {"id": c, "name": "Final"}

        def quota(self, _c):
            return {"attempts_allowed": 3, "attempts_used": 0}

        def start_session(self, _c):
            return {
                "token": "fake",
                "session_id": "fake-actual",
                "attempts_used": 0,
                "attempts_allowed": 3,
                "expires_at": 0,
                "page_url": "",
            }

    class Session:
        telemetry = Telemetry()
        on_transport = None
        session_id = "fake-actual"
        initial_observation = Observation(frames[0], 0, 100)

        def __init__(self):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def step(self, action, repeat):
            if repeat != 1:
                raise AssertionError("Unexpected repeat")
            actions.append(Action(action).name)
            i = len(actions)
            return Observation(frames[min(i, len(frames) - 1)], i, 4 if i >= 6 else 100 - i)

        def checkin(self):
            actions.append("CHECKIN")
            return NS(goal_tier="fake", points=0, max_points=0)

        def abort(self, reason=""):
            raise AssertionError(f"Unexpected fake abort: {reason}")

    class UI:
        @contextlib.contextmanager
        def status(self, *_a):
            yield

        def confirm(self, *_a, **_kw):
            return True

        def session_started(self, **_kw):
            pass

        def result(self, *_a, **_kw):
            pass

        def report_reminder(self, *_a, **_kw):
            pass

        def note(self, *_a, **_kw):
            pass

        def warn(self, *_a, **_kw):
            pass

    class Display:
        def __init__(self):
            self.i = 0

        def poll(self):
            self.i += 1
            pulses = ("m",) if self.i == 2 else ("a",) if self.i == 4 else ()
            keys = ("up",) if self.i == 3 else ()
            return NS(alive=True, fresh=True, keys=frozenset(keys), pulses=frozenset(pulses))

        def restart(self):
            return True

    display = Display()
    operator = Operator(display, challenge_id=CHALLENGE_ID)
    checks = []
    with tempfile.TemporaryDirectory(prefix="actual-fake-sdk-") as temp:
        writer = EventWriter(temp)
        writer.start()
        writer.offer({"event": "logger_ready"})
        deadline = time.monotonic() + 3
        while not writer.events and time.monotonic() < deadline:
            time.sleep(0.01)
        if not writer.events:
            raise RuntimeError("Fake logger failed")
        managed = ActualManagedAgent(agent, display, None, operator, writer)

        class BoundedRecordingAgent(ActualRecordingAgent):
            calls = 0

            def act(self, obs):
                self.calls += 1
                if self.calls > 80:
                    raise AssertionError("Fake SDK replay stalled in HOLD")
                return super().act(obs)

        recorded = BoundedRecordingAgent(managed, writer)
        guard = guarded_actual_client(
            Client,
            operator,
            lambda: checks.append("ack") or True,
            lambda: checks.append("approve") or True,
        )
        with (
            mock.patch.object(
                socket.socket, "connect", side_effect=AssertionError("network forbidden")
            ),
            mock.patch.object(rest, "Client", guard),
            mock.patch.object(sdk_session, "redeem", return_value=Session()),
            mock.patch.object(sdk_agent, "_require_current", lambda *_a, **_kw: None),
            mock.patch.object(reservations, "remember", lambda *_a: None),
            mock.patch.object(reservations, "forget", lambda *_a: None),
            mock.patch.object(Operator, "_read", lambda *_a: None),
        ):
            result = sdk_agent._run(
                recorded,
                CHALLENGE_ID,
                UI(),
                object(),
                "fake",
                SERVER,
                1,
                False,
                0,
                False,
                True,
                False,
                {},
            )
        if (
            result is None
            or not actions
            or actions[-1] != "CHECKIN"
            or checks != ["ack", "approve"]
        ):
            raise AssertionError("Fake SDK run did not reach controlled check-in")
        history = managed.arbiter.history
        if (
            not any(x[0] == "manual" for x in history)
            or not any(x[0] == "manual_action" for x in history)
            or not any(x[0] == "auto" for x in history)
        ):
            raise AssertionError("Manual takeover or resumption not exercised")
        print(
            json.dumps(
                {
                    "network_calls": 0,
                    "map": "actual GTSAM",
                    "actual_targets": 4,
                    "fake_actions": actions,
                    "operator_history": history,
                    "note": "Recorded exploration frames are not action-matched; CHECKIN was "
                    "triggered by the fake low-step budget. This is not a navigation performance "
                    "result.",
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
