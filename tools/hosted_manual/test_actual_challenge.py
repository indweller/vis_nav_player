"""Restricted-challenge safety tests using fake sessions and no server."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from actual_guard import (
    ActualManagedAgent,
    ActualRecordingAgent,
    guarded_actual_client,
    validate_actual,
)
from safety import ACTUAL_CHALLENGE_ID as ID
from safety import SERVER, Operator
from test_control import Agent, controls, observation
from vis_nav_sdk import Action
from vis_nav_sdk.errors import SimError


@pytest.mark.parametrize(
    "challenge,quota",
    [
        ({"id": "fa948e96c322", "name": "Practice"}, {"attempts_allowed": 3, "attempts_used": 0}),
        ({"name": "Final"}, {"attempts_allowed": 3, "attempts_used": 0}),
        ({"id": ID, "name": "Practice"}, {"attempts_allowed": 3, "attempts_used": 0}),
        ({"id": ID, "name": "Final"}, {"attempts_allowed": None, "attempts_used": 0}),
        ({"id": ID, "name": "Final"}, {"attempts_allowed": 3}),
        ({"id": ID, "name": "Final"}, {"attempts_allowed": 3, "attempts_used": 3}),
        ({"id": ID, "name": "Final"}, {"attempts_allowed": 3, "attempts_used": -1}),
        ({"id": ID, "name": "Final"}, {"attempts_allowed": 3, "attempts_used": False}),
        (
            {"id": ID, "name": "Final"},
            {"attempts_allowed": 3, "attempts_used": 0, "reservation": {}},
        ),
    ],
)
def test_incorrect_or_unknown_identity_and_attempts_rejected(challenge, quota):
    with pytest.raises(SimError):
        validate_actual(challenge, quota)


def test_distinct_acknowledgment_and_approval_required_before_reservation():
    calls = []

    class Base:
        server = SERVER

        def challenge(self, _):
            return {"id": ID, "name": "Final"}

        def quota(self, _):
            return {"attempts_allowed": 3, "attempts_used": 1}

        def start_session(self, _):
            calls.append("reserved")
            return {"session_id": "fake"}

    state = NS()
    client = guarded_actual_client(Base, state, lambda: False, lambda: True)()
    client.challenge(ID)
    with pytest.raises(SimError, match="acknowledgment declined"):
        client.quota(ID)
    with pytest.raises(SimError, match="not verified"):
        client.start_session(ID)
    assert calls == []
    client = guarded_actual_client(Base, state, lambda: True, lambda: False)()
    client.challenge(ID)
    client.quota(ID)
    with pytest.raises(SimError, match="approval declined"):
        client.start_session(ID)
    assert calls == []
    client = guarded_actual_client(Base, state, lambda: True, lambda: True)()
    client.challenge(ID)
    client.quota(ID)
    client.start_session(ID)
    assert calls == ["reserved"]
    assert state.uncertainty_acknowledged and state.actual_attempt_approved
    with pytest.raises(SimError, match="not verified"):
        client.start_session(ID)


def test_logging_failure_causes_hold_without_movement():
    agent = Agent()
    operator = Operator(NS(restart=lambda: None), challenge_id=ID)
    operator.cutoff = 10**12
    writer = NS(errors=1, dropped=0, thread=None)
    managed = ActualManagedAgent(agent, NS(poll=lambda: controls()), None, operator, writer)
    assert managed.act(observation(0)) == (Action.IDLE, 0)
    assert managed.arbiter.mode == "hold" and not agent.calls


def test_synchronous_recording_failure_suppresses_pending_action():
    from test_recording import Writer, fake_managed

    writer = Writer()
    writer.errors = 0

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    writer.offer = broken
    managed = fake_managed((Action.FORWARD, 1))
    managed.operator = NS(abort_requested=False, locked_reason=None)
    managed.arbiter._hold = lambda _reason: (Action.IDLE, 0)
    recorder = ActualRecordingAgent(managed, writer)
    recorder.live = True
    obs = NS(step=0, steps_left=10, image=np.zeros((2, 2, 3), np.uint8))
    assert recorder.act(obs) == (Action.IDLE, 0)
    assert managed.arbiter.transport_uncertain and writer.dropped == 1


def test_missing_live_goal_holds_without_action(monkeypatch):
    import geometry

    monkeypatch.setattr(Operator, "_read", lambda self: None)
    agent = Agent()
    agent.setup = lambda _info: None
    agent.goal = None
    agent.store = NS(
        grid=NS(origin=np.array([-7.8, -7.8]), log_odds=np.zeros((312, 312)), res=0.05)
    )
    agent.planner = NS(plan=lambda *_a: object())
    operator = Operator(NS(restart=lambda: None), clock=lambda: 10.0, challenge_id=ID)
    operator.reservation_started = 0.0
    writer = NS(errors=0, dropped=0, thread=NS(is_alive=lambda: True))
    managed = ActualManagedAgent(agent, NS(poll=lambda: controls()), None, operator, writer)
    info = NS(
        session_id="fake",
        challenge={"id": ID, "name": "Final"},
        limits=NS(session_timeout_s=600, attempts_allowed=3),
        camera=NS(**geometry.CAMERA),
        targets=[None] * 4,
    )
    managed.setup(info)
    assert managed.act(observation(0)) == (Action.IDLE, 0)
    assert "could not be localized" in operator.locked_reason and not agent.calls


def test_actual_session_conflict_locks_movement(monkeypatch):
    monkeypatch.setattr(Operator, "_read", lambda self: None)
    operator = Operator(NS(restart=lambda: None), clock=lambda: 1.0, challenge_id=ID)
    operator.reservation_started = 0.0
    operator.setup(
        NS(
            challenge={"id": "fa948e96c322", "name": "Practice"},
            limits=NS(session_timeout_s=100, attempts_allowed=3),
        )
    )
    assert "conflicts" in operator.locked_reason


def test_actual_cli_rejects_scipy_and_unverified_map(monkeypatch, tmp_path):
    import launch

    with pytest.raises(SystemExit):
        launch.main(["--offline-check", "--challenge", "actual"])
    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: True))
    with pytest.raises(RuntimeError, match="verified actual GTSAM"):
        launch.hosted("scipy", challenge="actual")
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "run_manifest.json").write_text(
        '{"challenge_id":"fa948e96c322","challenge":"practice","map":"gtsam"}'
    )
    monkeypatch.setattr("vis_nav_sdk.session.check_decoder", lambda: None)
    fake = NS(store=NS(grid=NS(log_odds=np.zeros((312, 312)))))
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        launch.hosted("gtsam", challenge="actual", prepared=(tmp_path, data, fake))


def test_actual_noninteractive_launch_never_starts_preflight(monkeypatch):
    import launch

    called = []
    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: False))
    monkeypatch.setattr(launch, "offline_check", lambda *_a, **_kw: called.append("preflight"))
    with pytest.raises(SystemExit, match="interactive terminal"):
        launch.main(["--viewer", "--challenge", "actual", "--map", "gtsam"])
    assert called == []


@pytest.mark.parametrize(
    "answer,expected", [("", False), ("yes", False), ("ACK 8869523a7415", True)]
)
def test_uncertainty_ack_requires_exact_challenge_specific_text(monkeypatch, answer, expected):
    import launch

    monkeypatch.setattr("builtins.input", lambda _prompt: answer)
    assert launch.acknowledge_actual() is expected


@pytest.mark.parametrize(
    "answer,expected", [("", False), ("yes", False), ("START 8869523a7415", True)]
)
def test_attempt_approval_requires_exact_challenge_specific_text(monkeypatch, answer, expected):
    import launch

    monkeypatch.setattr("builtins.input", lambda _prompt: answer)
    assert launch.approve_actual() is expected


def test_analyzer_selects_actual_run_only(monkeypatch, tmp_path):
    import json

    import analyze

    script = tmp_path / "tools/hosted_manual/analyze.py"
    script.parent.mkdir(parents=True)
    script.touch()
    base = tmp_path / "results/41x41_hosted_development_runs/runs"
    for name, challenge in [
        ("recovery_gtsam_manual_999", "practice"),
        ("recovery_actual_gtsam_manual_001", "actual"),
    ]:
        run = base / name
        run.mkdir(parents=True)
        (run / "run_manifest.json").write_text(
            json.dumps({"challenge": challenge, "map": "gtsam", "challenge_id": ID})
        )
        (run / "events.jsonl").write_text(
            json.dumps({"event": "observation", "returned_action": "CHECKIN", "repeat": 1}) + "\n"
        )
    monkeypatch.setattr(analyze, "__file__", str(script))
    analyze.main(["--latest", "--challenge", "actual", "--map", "gtsam"])
    reports = list((base / "recovery_actual_gtsam_manual_001" / "analysis").glob("*/summary.json"))
    assert len(reports) == 1 and json.loads(reports[0].read_text())["challenge_id"] == ID
    assert not (base / "recovery_gtsam_manual_999" / "analysis").exists()
