"""Offline deterministic tests of the experimental arbiter; no SDK sessions."""

from types import SimpleNamespace as NS

import pytest
from control import WAIT, ManualArbiter
from vis_nav_sdk import Action


def controls(*, keys=(), pulses=(), good=True):
    return NS(alive=good, fresh=good, keys=frozenset(keys), pulses=frozenset(pulses))


def observation(step):
    return NS(step=step, steps_left=100, image=object())


class Agent:
    def __init__(self):
        self.queue = ["FORWARD", "FORWARD"]
        self.last = None
        self.mode = "nav"
        self.checkin_reason = None
        self.stall_forwards = 0
        self.replan_pending = False
        self.update = NS(estimate=(0, 0, 0))
        self.calls = []
        self.navigator = NS(path="stale", update=self.update_nav)

    def update_nav(self, image, action, estimate=None):
        self.calls.append(("update", action, estimate))
        return NS(estimate=(0, 0, 0), path="new", waypoint=(1, 0), replan="initial")

    def _move(self, name, _obs):
        self.last = name
        self.calls.append(("move", name))
        return getattr(Action, name), 1

    def _decide(self, _obs):
        self.calls.append(("decide",))
        return "nav", ["LEFT"]

    def _checkin(self, reason):
        self.calls.append(("checkin", reason))
        return Action.CHECKIN, 1

    def act(self, _obs):
        self.calls.append(("auto",))
        self.last = "FORWARD"
        return Action.FORWARD, 1


def test_manual_takes_ownership_clears_recovery_queue_tracks_and_replans():
    agent = Agent()
    agent.mode = "stall_recovery"
    arbiter = ManualArbiter(agent)
    assert arbiter.act(observation(0), controls(pulses=("m",))) == WAIT
    assert agent.queue == []
    assert arbiter.act(observation(0), controls(keys=("up",))) == (Action.FORWARD, 1)
    assert arbiter.act(observation(1), controls(keys=("left",))) == (Action.LEFT, 1)
    assert arbiter.act(observation(2), controls(pulses=("a",))) == (Action.LEFT, 1)
    assert arbiter.mode == "auto"
    assert [(c[1] if len(c) > 1 else None) for c in agent.calls if c[0] == "update"] == [
        None,
        "FORWARD",
        "LEFT",
        None,
    ]
    assert agent.calls[-2:] == [("decide",), ("move", "LEFT")]


@pytest.mark.parametrize("reason", ["closed", "frozen", "crashed"])
def test_failed_viewer_holds_manual_and_requires_explicit_rearm(reason):
    del reason
    agent = Agent()
    a = ManualArbiter(agent)
    a.act(observation(0), controls(pulses=("m",)))
    assert a.act(observation(0), controls(good=False, keys=("up",))) == WAIT
    assert a.mode == "hold"
    assert a.act(observation(0), controls(keys=("up",))) == WAIT
    assert a.act(observation(0), controls(pulses=("a",))) == WAIT
    assert a.act(observation(0), controls(pulses=("m",))) == WAIT
    assert a.mode == "manual"
    assert a.act(observation(0), controls(keys=("up",))) == (Action.FORWARD, 1)


def test_viewer_failure_has_no_effect_on_autonomous_action():
    a = ManualArbiter(Agent())
    assert a.act(observation(0), controls(good=False)) == (Action.FORWARD, 1)
    assert a.mode == "auto"


def test_stale_acknowledgement_never_reissues_action_or_rearms():
    agent = Agent()
    a = ManualArbiter(agent)
    assert a.act(observation(0), controls()) == (Action.FORWARD, 1)
    assert a.act(observation(0), controls(pulses=("m",), keys=("up",))) == WAIT
    assert a.transport_uncertain and a.mode == "hold"
    assert a.act(observation(1), controls(pulses=("m",), keys=("up",))) == WAIT
    assert agent.calls == [("auto",)]


def test_automatic_stall_quit_is_suppressed():
    agent = Agent()

    def quit_action(_):
        agent.checkin_reason = "unresolved_stall"
        return Action.QUIT, 1

    agent.act = quit_action
    a = ManualArbiter(agent)
    assert a.act(observation(0), controls()) == WAIT
    assert a.mode == "hold"
    assert a.act(observation(0), controls()) == WAIT


def test_conflicting_arrows_do_not_move():
    a = ManualArbiter(Agent())
    a.act(observation(0), controls(pulses=("m",)))
    assert a.act(observation(0), controls(keys=("up", "down"))) == WAIT


def test_sdk_adapter_display_exception_is_safe():
    from managed_agent import ManagedAgent

    class BrokenDisplay:
        def poll(self):
            raise OSError("display crash")

    agent = Agent()
    managed = ManagedAgent(agent, BrokenDisplay())
    # An unavailable display does not change autonomous decisions.
    assert managed.act(observation(0)) == (Action.FORWARD, 1)
    managed.arbiter.mode = "manual"
    assert managed.act(observation(1)) == WAIT
    assert managed.arbiter.mode == "hold"


def test_takeover_requires_release_of_previously_held_arrow():
    agent = Agent()
    arbiter = ManualArbiter(agent)
    assert arbiter.act(observation(0), controls(pulses=("m",), keys=("up",))) == WAIT
    assert arbiter.act(observation(0), controls(keys=("up",))) == WAIT
    assert arbiter.act(observation(0), controls()) == WAIT
    assert arbiter.act(observation(0), controls(keys=("up",))) == (Action.FORWARD, 1)
