"""Guard, operator, and cutoff tests: no hosted access."""

from types import SimpleNamespace as NS

import pytest
from managed_agent import ManagedAgent
from safety import CHALLENGE_ID, SERVER, Operator, guarded_client, validate
from test_control import Agent, controls, observation
from vis_nav_sdk import Action
from vis_nav_sdk.errors import SimError


@pytest.mark.parametrize(
    "name", ["Practice — Large (41 × 41)", "Practice - Large 41x41", "development"]
)
def test_practice_metadata(name):
    assert validate({"id": CHALLENGE_ID, "name": name}, {"attempts_allowed": None}) == "unlimited"


@pytest.mark.parametrize(
    "challenge,quota",
    [
        ({"id": "wrong", "name": "Practice"}, {"attempts_allowed": None}),
        ({"id": CHALLENGE_ID, "name": "Final"}, {"attempts_allowed": None}),
        ({"id": CHALLENGE_ID, "name": "Practice", "is_final": True}, {"attempts_allowed": None}),
        ({"id": CHALLENGE_ID, "name": "Practice"}, {"attempts_allowed": 2}),
        ({"id": CHALLENGE_ID, "name": "Practice"}, {"attempts_allowed": None, "reservation": {}}),
    ],
)
def test_guard_rejects_conflict(challenge, quota):
    with pytest.raises(SimError):
        validate(challenge, quota)


def test_unknown_quota_requires_explicit_acceptance():
    calls = []

    class Base:
        server = SERVER

        def challenge(self, _):
            return {"id": CHALLENGE_ID, "name": "Practice"}

        def quota(self, _):
            return {}

        def start_session(self, _):
            calls.append("reserve")

    state = NS(reservation_started=None)
    client = guarded_client(Base, state, lambda: False)()
    client.challenge(CHALLENGE_ID)
    with pytest.raises(SimError):
        client.quota(CHALLENGE_ID)
    with pytest.raises(SimError):
        client.start_session(CHALLENGE_ID)
    assert calls == []
    client = guarded_client(Base, state, lambda: True)()
    client.challenge(CHALLENGE_ID)
    client.quota(CHALLENGE_ID)
    client.start_session(CHALLENGE_ID)
    assert calls == ["reserve"] and state.reservation_started is not None


def test_gtsam_guard_requires_authoritative_challenge_id():
    with pytest.raises(SimError, match="ID not established"):
        validate({"name": "Practice"}, {"attempts_allowed": None}, require_identity=True)
    assert (
        validate({"id": CHALLENGE_ID, "name": "Practice"}, {}, require_identity=True) == "unknown"
    )


def test_operator_shutdown_is_explicit_and_restart_does_not_abort():
    calls = []
    operator = Operator(NS(restart=lambda: calls.append("restart")))
    operator.command("RESTART")
    operator.command("QUIT")
    assert calls == ["restart"] and not operator.abort_requested
    operator.command("QUIT YES")
    assert operator.abort_requested and operator.abort_reason == "operator_requested"


def test_cutoff_only_quits_while_hold_and_does_not_claim_server_result():
    now = [99.0]
    operator = Operator(NS(restart=lambda: None), clock=lambda: now[0])
    operator.reservation_started = 0
    operator.cutoff = 100
    display = NS(poll=lambda: controls())
    managed = ManagedAgent(Agent(), display, operator=operator)
    assert managed.act(observation(0)) == (Action.FORWARD, 1)
    managed.arbiter.mode = "hold"
    assert managed.act(observation(1)) == (Action.IDLE, 0)
    now[0] = 100.0
    assert managed.act(observation(1)) == (Action.QUIT, 1)
    assert operator.abort_reason == "conservative_hold_cutoff"


def test_invalid_deadline_never_moves_and_requires_operator():
    operator = Operator(NS(restart=lambda: None))
    managed = ManagedAgent(Agent(), NS(poll=lambda: controls()), operator=operator)
    assert managed.act(observation(0)) == (Action.IDLE, 0)
    assert managed.arbiter.mode == "hold"
    operator.command("QUIT YES")
    assert managed.act(observation(0)) == (Action.QUIT, 1)


def test_expired_cutoff_before_first_action_never_moves():
    operator = Operator(NS(restart=lambda: None), clock=lambda: 101.0)
    operator.cutoff = 100.0
    managed = ManagedAgent(Agent(), NS(poll=lambda: controls()), operator=operator)
    assert managed.act(observation(0)) == (Action.IDLE, 0)
    assert managed.arbiter.mode == "hold"
    assert managed.act(observation(0)) == (Action.QUIT, 1)
    assert operator.abort_reason == "conservative_hold_cutoff"


def test_noninteractive_launch_fails_before_checks_or_session(monkeypatch):
    import launch

    calls = []
    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: False))
    monkeypatch.setattr(launch, "offline_check", lambda: calls.append("check"))
    monkeypatch.setattr(launch, "hosted", lambda: calls.append("hosted"))
    with pytest.raises(SystemExit, match="interactive terminal"):
        launch.main(["--viewer"])
    assert calls == []


def test_conflicting_session_metadata_locks_out_movement(monkeypatch):
    monkeypatch.setattr(Operator, "_read", lambda self: None)
    operator = Operator(NS(restart=lambda: None), clock=lambda: 1.0)
    operator.reservation_started = 0.0
    operator.setup(
        NS(
            challenge={"id": "wrong", "name": "Final"},
            limits=NS(session_timeout_s=100, attempts_allowed=None),
        )
    )
    assert operator.locked_reason
    managed = ManagedAgent(
        Agent(), NS(poll=lambda: controls(pulses=("m",), keys=("up",))), operator=operator
    )
    assert managed.act(observation(0)) == (Action.IDLE, 0)
    assert managed.act(observation(0)) == (Action.IDLE, 0)
    assert managed.arbiter.mode == "hold"


def test_failed_offline_safety_gate_prevents_hosted_path(monkeypatch):
    import launch

    calls = []
    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: True))

    def fail():
        raise SystemExit("offline test failed")

    monkeypatch.setattr(launch, "offline_check", fail)
    monkeypatch.setattr(launch, "hosted", lambda: calls.append("hosted"))
    with pytest.raises(SystemExit, match="offline test failed"):
        launch.main(["--viewer"])
    assert not calls
