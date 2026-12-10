"""Offline safety tests: fake sessions only, never hosted or a simulator."""

import contextlib
import json
import os
import signal
import time
from types import SimpleNamespace

import analyze
import launch
import numpy as np
import pytest
import vis_nav_sdk.agent as sdk_agent
import vis_nav_sdk.local as sdk_local
from hosted_support import CHALLENGE_ID, SERVER, ObservedAgent, guard_client, validate_challenge
from isolated_viewer import IsolatedViewer
from map_agent import MapAgent
from vis_nav_sdk import Action
from vis_nav_sdk.errors import SimError
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry


@pytest.mark.parametrize(
    "challenge,quota",
    [
        ({"id": CHALLENGE_ID, "name": "41 Development"}, {}),
        ({"id": CHALLENGE_ID, "name": "41 Development"}, {"attempts_allowed": 3}),
        ({"id": CHALLENGE_ID, "name": "41 Final"}, {"attempts_allowed": None}),
        ({"id": CHALLENGE_ID, "name": "Development", "is_final": True}, {"attempts_allowed": None}),
        (
            {"id": CHALLENGE_ID, "name": "Development", "is_development": False},
            {"attempts_allowed": None},
        ),
        ({"id": CHALLENGE_ID, "name": "41 Challenge"}, {"attempts_allowed": None}),
        ({"id": "different", "name": "Development"}, {"attempts_allowed": None}),
        ({"name": "Development"}, {"attempts_allowed": None}),
    ],
)
def test_identity_or_policy_ambiguity_fails_closed(challenge, quota):
    with pytest.raises(SimError):
        validate_challenge(challenge, quota)


def test_guard_blocks_reservation_without_verified_identity():
    calls = []

    class Client:
        server = SERVER

        def __init__(self):
            pass

        def challenge(self, c):
            return {"id": c, "name": "Final"}

        def quota(self, c):
            return {"attempts_allowed": None}

        def start_session(self, c):
            calls.append(c)

    client = guard_client(Client)()
    with pytest.raises(SimError):
        client.start_session(CHALLENGE_ID)
    client.challenge(CHALLENGE_ID)
    with pytest.raises(SimError):
        client.quota(CHALLENGE_ID)
    assert not calls


def test_guard_accepts_only_explicit_unlimited_development():
    result = validate_challenge(
        {"id": CHALLENGE_ID, "name": "41x41 Development"}, {"attempts_allowed": None}
    )
    assert result["id"] == CHALLENGE_ID


def test_launcher_refuses_noninteractive_before_copy_or_sdk(monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "UI", lambda: SimpleNamespace(interactive=False))
    monkeypatch.setattr(launch, "create_run", lambda *a, **k: calls.append("copy"))
    with pytest.raises(SystemExit, match="interactive terminal"):
        launch.main(["--variant", "recovery", "--headless"])
    assert not calls


def test_hosted_mode_is_disabled_until_quit_policy_is_resolved(monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "UI", lambda: SimpleNamespace(interactive=True))
    monkeypatch.setattr(launch, "create_run", lambda *a, **k: calls.append("copy"))
    with pytest.raises(SystemExit, match="QUIT policy clarification"):
        launch.main(["--variant", "recovery", "--headless"])
    assert not calls


def test_logging_failure_does_not_change_action():
    class FailingWriter:
        dropped = 0

        def offer(self, *a, **k):
            raise OSError("disk failed")

    SimpleNamespace(
        status=None, sigma_m=0.1, lost=False, jump=0, rejected=0, layout=0.8, candidate=None
    )

    class Estimate:
        status = None
        sigma_m = 0.1
        lost = False
        jump = 0
        rejected = 0
        layout = 0.8
        candidate = None

        def __getitem__(self, item):
            return (0.0, 0.0, 0.0)[item]

    agent = SimpleNamespace(
        act=lambda obs: (Action.FORWARD, 1),
        update=SimpleNamespace(estimate=Estimate(), waypoint=None, replan=None, path=None),
        mode="nav",
        localiser=SimpleNamespace(source="vo"),
        goal=(1, 0, 0),
        guarded=False,
        homing=False,
        homing_steps=0,
        view=None,
        checkin_reason=None,
    )
    writer = FailingWriter()
    observed = ObservedAgent(agent, writer)
    observed.live = True
    obs = Observation(np.zeros((4, 4, 3), np.uint8), step=0, steps_left=10)
    assert observed.act(obs) == (Action.FORWARD, 1)
    assert writer.dropped == 1


def test_logging_failure_does_not_change_recovery_or_its_bounded_quit():
    class FailingWriter:
        dropped = 0
        calls = 0

        def offer(self, *args, **kwargs):
            self.calls += 1
            raise OSError("disk failed")

    def controller():
        agent = MapAgent.__new__(MapAgent)
        agent.reset()
        agent.config = SimpleNamespace(guard_m=0.07)
        agent.localiser = SimpleNamespace(
            last_vo=(0.001, 0.0, 0.0), grey_diff=0.5, ticks=0, source="vo"
        )

        def update(*_):
            agent.localiser.ticks += 1
            return SimpleNamespace(estimate=None, replan=None, waypoint=None, path=None)

        agent.navigator = SimpleNamespace(update=update, path=None)
        agent._decide = lambda _: ("nav", ["FORWARD"])
        agent._centre_range = lambda: float("inf")
        return agent

    def run(wrapped):
        agent = controller()
        if wrapped:
            observed = ObservedAgent(agent, FailingWriter())
            observed.live = True
        else:
            observed = agent
        image = np.zeros((4, 4, 3), np.uint8)
        actions = []
        for tick in range(250):
            action, repeat = observed.act(Observation(image, tick, 1000))
            actions.append((action, repeat))
            if action == Action.QUIT:
                break
        return actions, agent.recovery_events, observed.writer.calls if wrapped else 0

    baseline, expected_events, _ = run(False)
    observed, actual_events, failed_calls = run(True)
    assert observed == baseline
    assert actual_events == expected_events
    assert [event["attempt"] for event in actual_events] == [1, 2, 3, 4]
    assert failed_calls == len(baseline)
    assert baseline[-1][0] == Action.QUIT


def test_analyzer_handles_partial_log_without_server(tmp_path, monkeypatch):
    run = tmp_path / "runs/recovery_manual_001"
    run.mkdir(parents=True)
    data = run / "data"
    data.mkdir()
    np.savez(
        data / "map_graph.npz", log_odds=np.zeros((10, 10)), origin=np.array([-1.0, -1.0]), res=0.2
    )
    (run / "run_manifest.json").write_text(
        json.dumps({"variant": "recovery", "private_data": str(data)})
    )
    event = {
        "event": "observation",
        "sequence": 0,
        "index": 0,
        "steps_left": 10,
        "returned_action": "FORWARD",
        "controller_mode": "nav",
        "estimated_pose_xyyaw_rad": [0.0, 0.0, 0.0],
        "sigma_m": 0.02,
        "lost": False,
        "wall_guard": False,
        "homing": False,
        "path": None,
    }
    (run / "events.jsonl").write_text(json.dumps(event) + "\n")
    monkeypatch.chdir(tmp_path)
    analyze.main(["--variant", "recovery", "--run", str(run), "--replay"])
    summaries = list((run / "analysis").glob("*/summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text())
    assert summary["events"] == 1 and not summary["complete_frame_log"]
    assert summary["offline_replay"].startswith("not run")


def test_analyzer_resolves_historical_manifest_after_workspace_move(tmp_path, monkeypatch):
    root = tmp_path / "moved"
    script = root / "results/41x41_hosted_development_runs/analyze.py"
    script.parent.mkdir(parents=True)
    script.touch()
    data = script.parent / "runs/offline_example/data"
    data.mkdir(parents=True)
    run = script.parent / "actual_agent_equivalence"
    run.mkdir()
    monkeypatch.setattr(analyze, "__file__", str(script))
    old = "/old/workspace/results/41x41_hosted_development_runs/runs/offline_example/data"
    assert analyze.private_data_path(run, {"private_data": old}) == data


def fake_info():
    return SimpleNamespace(
        camera=SimpleNamespace(width=32, height=24),
        challenge={"id": CHALLENGE_ID, "name": "Development"},
        limits=SimpleNamespace(attempts_allowed=None, attempts_used=0, max_steps=500, max_repeat=1),
        session_id="offline-fake",
        targets=[np.zeros((24, 32, 3), np.uint8) for _ in range(4)],
    )


def test_official_viewer_renders_in_separate_process_offline():
    viewer = IsolatedViewer(env_extra={"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"})
    try:
        viewer.open()
        viewer.attach(fake_info())
        obs = Observation(np.zeros((24, 32, 3), np.uint8), 0, 10)
        viewer.update(obs, Telemetry(), SimpleNamespace(hud=lambda: ["estimated pose"]))
        assert viewer.rendered.wait(8), f"Official SDK viewer did not render: {viewer.state}"
        assert not viewer.closed
    finally:
        viewer.close()


class FakeUI:
    @contextlib.contextmanager
    def status(self, *args):
        yield

    def local_started(self, *args):
        pass

    def result(self, *args, **kwargs):
        pass

    def report_reminder(self, *args):
        pass

    def note(self, *args, **kwargs):
        pass


def drive_fake_sdk(monkeypatch, viewer=None, disruption=None):
    actions = []
    result = SimpleNamespace(goal_tier="perfect", points=10, max_points=10)

    class Session:
        seed = 8
        motion_seed = 9
        simulator = SimpleNamespace(motion_noise=None)
        info = fake_info()
        telemetry = Telemetry()
        on_transport = None
        initial_observation = Observation(np.zeros((24, 32, 3), np.uint8), 0, 500)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def step(self, action, ticks):
            actions.append(int(action))
            if len(actions) == 1 and disruption:
                disruption(viewer)
            return Observation(np.zeros((24, 32, 3), np.uint8), len(actions), 500 - len(actions))

        def checkin(self):
            return result

        def abort(self, reason=""):
            raise AssertionError(f"unexpected session abort: {reason}")

    class Agent:
        def __init__(self):
            self.n = 0

        def setup(self, info):
            pass

        def act(self, obs):
            self.n += 1
            return (Action.FORWARD, 1) if self.n <= 25 else (Action.CHECKIN, 1)

        def hud(self):
            return ["test"]

        def panel(self):
            return None

        def finish(self, result):
            pass

    monkeypatch.setattr(sdk_local, "local_session", lambda *a, **k: Session())
    monkeypatch.setattr(sdk_agent, "_require_current", lambda *a, **k: None)
    monkeypatch.setattr(sdk_agent, "preflight", lambda a: None)
    got = sdk_agent._run(
        Agent(),
        "local:8",
        FakeUI(),
        object(),
        None,
        None,
        1,
        viewer or False,
        0,
        True,
        True,
        False,
        {"textures": object()},
    )
    assert got is result
    return actions


@pytest.mark.parametrize("kind", ["close", "freeze", "crash"])
def test_viewer_closure_freeze_or_crash_cannot_change_sdk_actions(monkeypatch, kind):
    baseline = drive_fake_sdk(monkeypatch)
    viewer = IsolatedViewer(env_extra={"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"})
    viewer.open()

    def disrupt(v):
        if kind == "close":
            v._offer({"kind": "close_display"})
        elif kind == "freeze":
            os.kill(v.process.pid, signal.SIGSTOP)
        else:
            v.process.kill()
        if kind != "freeze":
            deadline = time.monotonic() + 3
            while v.process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert v.process.poll() is not None, f"viewer {kind} was not observed"

    try:
        actions = drive_fake_sdk(monkeypatch, viewer, disrupt)
        assert actions == baseline == [int(Action.FORWARD)] * 25
        assert int(Action.QUIT) not in actions
        assert viewer.closed is False
    finally:
        if kind == "freeze":
            with contextlib.suppress(ProcessLookupError):
                os.kill(viewer.process.pid, signal.SIGCONT)
        viewer.close()
