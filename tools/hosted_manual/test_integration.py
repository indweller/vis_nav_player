"""End-to-end launcher test with SDK loop and an in-memory server, never a socket."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest
import vis_nav_sdk
import vis_nav_sdk.agent as sdk_agent
import vis_nav_sdk.reservations as reservations
import vis_nav_sdk.rest as rest
import vis_nav_sdk.session as sdk_session
from safety import CHALLENGE_ID, SERVER, Operator
from test_control import Agent, controls
from vis_nav_sdk import Action
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry
from vis_nav_sdk.viewer import Viewer


@pytest.mark.parametrize(
    "scenario", ["manual", "manual_viewer_loss", "autonomous_viewer_loss", "hold_cutoff"]
)
@pytest.mark.parametrize("map_variant", ["scipy", "gtsam"])
@pytest.mark.parametrize("challenge", ["practice", "actual"])
def test_integrated_hosted_launcher_uses_one_fake_session(
    monkeypatch, tmp_path, scenario, map_variant, challenge
):
    if challenge == "actual" and map_variant != "gtsam":
        pytest.skip("actual challenge only supports GTSAM")
    import cli
    import dashboard
    import display
    import geometry
    import isolated_viewer
    import launch
    import map_agent
    import prepare_run
    from safety import ACTUAL_CHALLENGE_ID

    actual = challenge == "actual"
    challenge_id = ACTUAL_CHALLENGE_ID if actual else CHALLENGE_ID

    actions, official_frames, local_frames, network = [], [], [], []
    image = np.zeros((24, 32, 3), np.uint8)
    image[0, 0, 0] = 19
    result = NS(goal_tier="perfect", points=10, max_points=10)
    info = NS(
        session_id="fake-session",
        challenge={"id": challenge_id, "name": "Final" if actual else "Practice"},
        limits=NS(max_repeat=1, session_timeout_s=600, attempts_allowed=3 if actual else None),
        camera=NS(**geometry.CAMERA) if actual else NS(width=32, height=24),
        targets=[image] * 4,
    )

    class LocalDisplay:
        def __init__(self):
            self.connected = False
            cases = {
                "manual": [
                    controls(),
                    controls(pulses=("m",)),
                    controls(keys=("up",)),
                    controls(keys=("left",)),
                    controls(pulses=("a",)),
                    controls(),
                ],
                "manual_viewer_loss": [
                    controls(),
                    controls(pulses=("m",)),
                    controls(good=False),
                    controls(),
                    controls(pulses=("m",)),
                    controls(keys=("up",)),
                    controls(pulses=("a",)),
                    controls(),
                    controls(),
                ],
                "autonomous_viewer_loss": [controls(good=False)] * 5,
                "hold_cutoff": [controls(), controls(pulses=("m",)), controls(good=False)],
            }
            self.control = iter(cases[scenario])

        def restart(self):
            return True

        def poll(self):
            return next(self.control) if self.connected else controls()

        def offer(self, frame):
            local_frames.append(int(frame[0, 0, 0]))

        def close(self):
            pass

    class Official(Viewer):
        def __init__(self):
            super().__init__()

        def open(self):
            pass

        def attach(self, *_a, **_kw):
            pass

        def update(self, obs, *_a):
            official_frames.append(int(obs.image[0, 0, 0]))

        def hold(self, *_a, **_kw):
            pass

        def close(self):
            pass

    class Base(Agent):
        def __init__(self, _data):
            super().__init__()
            grid = (
                NS(log_odds=np.zeros((312, 312)), origin=np.array([-7.8, -7.8]), res=0.05)
                if actual
                else object()
            )
            self.store = NS(grid=grid, poses=[np.array([[3.0, 4.0, 0.0]])])
            self.planner = NS(plan=lambda *_: object())
            self.goal = (1, 0, 0)
            self.guarded = False
            self.stall_recoveries = 0
            self.recovery_events = []
            self.localiser = NS(source="vo", last_vo=None)
            self.update = NS(estimate=(0, 0, 0), path=None, waypoint=None, replan=None)

        def update_nav(self, image, action, estimate=None):
            self.calls.append(("update", action, estimate))
            return NS(
                estimate=(0, 0, 0),
                path=NS(waypoints=np.array([[0, 0, 0], [1, 0, 0]])),
                waypoint=(1, 0),
                replan="initial",
            )

        def setup(self, _info):
            local.connected = True

        def finish(self, _result):
            pass

        def hud(self):
            return []

        def panel(self):
            return None

        def act(self, obs):
            if obs.step == 4:
                return Action.CHECKIN, 1
            return super().act(obs)

    class Board:
        def __init__(self, viewer, _grid, exploration):
            self.viewer = viewer
            if map_variant == "gtsam":
                assert np.array_equal(exploration[0], [[3.0, 4.0, 0.0]])

        def observe(self, obs, *_a, **_kw):
            self.viewer.offer(obs.image)

    class Client:
        server = SERVER

        def __init__(self, *_a, **_kw):
            self.api_key = "fake-key"

        def challenge(self, challenge):
            network.append(("challenge", challenge))
            return {"id": challenge_id, "name": "Final" if actual else "Practice — Large (41 × 41)"}

        def quota(self, challenge):
            network.append(("quota", challenge))
            return {"attempts_allowed": 3 if actual else None, "attempts_used": 0}

        def start_session(self, challenge):
            network.append(("reserve", challenge))
            return {
                "token": "fake",
                "session_id": "fake-session",
                "attempts_used": 1,
                "attempts_allowed": 3 if actual else None,
                "expires_at": 0,
                "page_url": "",
            }

    class Session:
        session_id = "fake-session"
        initial_observation = Observation(image, 0, 100)
        telemetry = Telemetry()
        on_transport = None

        def __init__(self):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def step(self, action, repeat):
            assert repeat == 1
            actions.append(Action(action))
            return Observation(image, len(actions), 100 - len(actions))

        def checkin(self):
            actions.append(Action.CHECKIN)
            return result

        def abort(self, reason=""):
            if scenario != "hold_cutoff":
                raise AssertionError(f"unexpected abort {reason}")
            actions.append(Action.QUIT)

    class UI:
        @contextmanager
        def status(self, *_a):
            yield

        def confirm(self, *_a, **_kw):
            return True

        def session_started(self, **_kw):
            pass

        def result(self, *_a, **_kw):
            pass

        def report_reminder(self, *_a):
            pass

        def note(self, *_a, **_kw):
            pass

        def warn(self, *_a):
            pass

    local = LocalDisplay()
    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: True))
    if map_variant == "gtsam":
        monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    monkeypatch.setattr(Operator, "_read", lambda self: None)
    if scenario == "hold_cutoff":
        monkeypatch.setattr(Operator, "cutoff_reached", lambda self: bool(actions))
    monkeypatch.setattr(display, "RestartableDisplay", lambda: local)
    monkeypatch.setattr(isolated_viewer, "IsolatedViewer", Official)
    monkeypatch.setattr(map_agent, "MapAgent", Base)
    monkeypatch.setattr(dashboard, "Dashboard", Board)
    monkeypatch.setattr(prepare_run, "create_run", lambda *_a, **_kw: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "load_dotenv", lambda *_a: None)
    monkeypatch.setattr(rest, "Client", Client)
    monkeypatch.setattr(sdk_session, "redeem", lambda *_a, **_kw: Session())
    monkeypatch.setattr(sdk_session, "check_decoder", lambda: None)
    monkeypatch.setattr(sdk_agent, "_require_current", lambda *_a, **_kw: None)
    monkeypatch.setattr(sdk_agent, "preflight", lambda *_a: None)
    monkeypatch.setattr(reservations, "remember", lambda *_a: None)
    monkeypatch.setattr(reservations, "forget", lambda *_a: None)

    def fake_run(agent, challenge, **kw):
        return sdk_agent._run(
            agent,
            challenge,
            UI(),
            object(),
            "fake-key",
            SERVER,
            1,
            kw["viewer"],
            0,
            True,
            True,
            False,
            {},
        )

    monkeypatch.setattr(vis_nav_sdk, "run", fake_run)
    if actual:
        import json

        data = tmp_path / "data"
        data.mkdir()
        (tmp_path / "run_manifest.json").write_text(
            json.dumps({"challenge_id": challenge_id, "challenge": "actual", "map": "gtsam"})
        )
        monkeypatch.setattr(launch, "acknowledge_actual", lambda: True)
        monkeypatch.setattr(launch, "approve_actual", lambda: True)
        launch.hosted("gtsam", prepared=(tmp_path, data, Base(data)), challenge="actual")
    elif map_variant == "gtsam":
        launch.hosted("gtsam", prepared=(tmp_path, tmp_path, Base(tmp_path)))
    else:
        launch.hosted()
    assert network == [
        ("challenge", challenge_id),
        ("quota", challenge_id),
        ("reserve", challenge_id),
    ]
    expected = {
        "manual": [Action.FORWARD, Action.FORWARD, Action.LEFT, Action.LEFT, Action.CHECKIN],
        "manual_viewer_loss": [
            Action.FORWARD,
            Action.FORWARD,
            Action.LEFT,
            Action.FORWARD,
            Action.CHECKIN,
        ],
        "autonomous_viewer_loss": [Action.FORWARD] * 4 + [Action.CHECKIN],
        "hold_cutoff": [Action.FORWARD, Action.QUIT],
    }
    assert actions == expected[scenario]
    assert len(official_frames) >= len(local_frames) > 0
    assert all(x == 19 for x in local_frames + official_frames)
    assert (tmp_path / "completion.json").is_file()
    assert (tmp_path / "events.jsonl").is_file()
    import json

    status = json.loads((tmp_path / "logging_status.json").read_text())
    assert not status["dropped"] and not status["errors"]
    if scenario == "hold_cutoff":
        completion = json.loads((tmp_path / "completion.json").read_text())
        assert completion["abort_request"] == "conservative_hold_cutoff"
        assert completion["abort_outcome"] == "requested; server outcome unconfirmed"
