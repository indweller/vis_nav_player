"""Exercise the real SDK loop with in-memory fake observations; no server or simulator."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import vis_nav_sdk.agent as sdk_agent
import vis_nav_sdk.local as sdk_local
from managed_agent import ManagedAgent
from test_control import Agent, controls
from vis_nav_sdk import Action
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry


class UI:
    @contextmanager
    def status(self, *_args):
        yield

    def local_started(self, *_args):
        pass

    def result(self, *_args, **_kw):
        pass

    def report_reminder(self, *_args):
        pass

    def note(self, *_args, **_kw):
        pass


def test_sdk_loop_one_owner_manual_handoff_and_return(monkeypatch):
    actions = []
    result = NS(goal_tier="perfect", points=10, max_points=10)
    info = NS(
        camera=NS(width=32, height=24),
        challenge={"name": "offline fake"},
        limits=NS(max_repeat=1),
        session_id="fake",
    )
    image = np.zeros((24, 32, 3), np.uint8)

    class Session:
        seed = 1
        motion_seed = 1
        simulator = NS(motion_noise=None)
        telemetry = Telemetry()
        initial_observation = Observation(image, 0, 100)
        on_transport = None

        def __init__(self):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def step(self, action, repeat):
            assert repeat == 1
            actions.append(Action(action))
            return Observation(image, len(actions), 100 - len(actions))

        def checkin(self):
            actions.append(Action.CHECKIN)
            return result

        def abort(self, reason=""):
            raise AssertionError(f"unexpected abort {reason}")

    class Base(Agent):
        def setup(self, _info):
            pass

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

    class Display:
        def __init__(self):
            self.statuses = iter(
                [
                    controls(),
                    controls(pulses=("m",)),
                    controls(keys=("up",)),
                    controls(keys=("left",)),
                    controls(pulses=("a",)),
                    controls(),
                ]
            )

        def poll(self):
            return next(self.statuses)

    monkeypatch.setattr(sdk_local, "local_session", lambda *a, **k: Session())
    monkeypatch.setattr(sdk_agent, "_require_current", lambda *a, **k: None)
    monkeypatch.setattr(sdk_agent, "preflight", lambda *_: None)
    agent = ManagedAgent(Base(), Display())
    got = sdk_agent._run(
        agent,
        "local:1",
        UI(),
        object(),
        None,
        None,
        1,
        False,
        0,
        True,
        True,
        False,
        {"textures": object()},
    )
    assert got is result
    assert actions == [Action.FORWARD, Action.FORWARD, Action.LEFT, Action.LEFT, Action.CHECKIN]
    assert agent.arbiter.history == [
        ("manual", "takeover"),
        ("manual_action", "FORWARD"),
        ("manual_action", "LEFT"),
        ("auto", "replanned"),
    ]
