"""Recorder and analyzer tests use fake telemetry only."""

import json
from types import SimpleNamespace as NS

import numpy as np
from analyze import analyze
from recording import RecordingAgent
from vis_nav_sdk import Action


class Writer:
    def __init__(self):
        self.rows = []
        self.dropped = 0

    def offer(self, event, image=None):
        self.rows.append(event)


def fake_managed(action):
    core = NS(
        update=None,
        goal=None,
        mode="nav",
        guarded=False,
        stall_forwards=0,
        stall_recoveries=0,
        recovery_events=[],
        localiser=NS(),
        checkin_reason=None,
    )
    return NS(agent=core, arbiter=NS(mode="manual", hold_reason=None), act=lambda _obs: action)


def test_repeat_wait_logged_once_and_movement_logged():
    managed = fake_managed((Action.IDLE, 0))
    writer = Writer()
    recorder = RecordingAgent(managed, writer)
    recorder.live = True
    obs = NS(step=0, steps_left=10, image=np.zeros((2, 2, 3), np.uint8))
    assert recorder.act(obs) == (Action.IDLE, 0)
    assert recorder.act(obs) == (Action.IDLE, 0)
    managed.act = lambda _: (Action.FORWARD, 1)
    assert recorder.act(obs) == (Action.FORWARD, 1)
    assert [row["sequence"] for row in writer.rows] == [0, 1]
    assert writer.rows[-1]["operator_mode"] == "manual"


def test_logger_failure_cannot_change_action():
    writer = Writer()

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    writer.offer = broken
    recorder = RecordingAgent(fake_managed((Action.FORWARD, 1)), writer)
    recorder.live = True
    obs = NS(step=0, steps_left=10, image=np.zeros((2, 2, 3), np.uint8))
    assert recorder.act(obs) == (Action.FORWARD, 1)
    assert writer.dropped == 1


def test_analyzer_distinguishes_manual_control(tmp_path):
    events = [
        {"event": "observation", "returned_action": "IDLE", "repeat": 0, "operator_mode": "hold"},
        {"event": "observation", "returned_action": "LEFT", "repeat": 1, "operator_mode": "manual"},
        {
            "event": "observation",
            "returned_action": "CHECKIN",
            "repeat": 1,
            "operator_mode": "auto",
        },
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(row) for row in events))
    summary = analyze(tmp_path)
    assert summary["manual_intervention"]
    assert summary["manual_actions"] == {"LEFT": 1}
    assert summary["recorded_actions"] == {"LEFT": 1, "CHECKIN": 1}
    assert summary["completion"] is None


def test_analyzer_latest_writes_unique_report(monkeypatch, tmp_path):
    import analyze as module

    script = tmp_path / "tools/hosted_manual/analyze.py"
    script.parent.mkdir(parents=True)
    script.touch()
    run = tmp_path / "results/41x41_hosted_development_runs/runs/recovery_manual_001"
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text("{}")
    (run / "events.jsonl").write_text(
        json.dumps(
            {
                "event": "observation",
                "returned_action": "LEFT",
                "repeat": 1,
                "operator_mode": "manual",
            }
        )
        + "\n"
    )
    monkeypatch.setattr(module, "__file__", str(script))
    module.main(["--latest"])
    reports = list((run / "analysis").glob("*/summary.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())["manual_actions"] == {"LEFT": 1}


def test_latest_does_not_fall_back_to_older_run_with_logs(monkeypatch, tmp_path):
    import analyze as module
    import pytest

    script = tmp_path / "tools/hosted_manual/analyze.py"
    script.parent.mkdir(parents=True)
    script.touch()
    base = tmp_path / "results/41x41_hosted_development_runs/runs"
    for name in ("recovery_manual_001", "recovery_manual_002"):
        run = base / name
        run.mkdir(parents=True)
        (run / "run_manifest.json").write_text("{}")
    (base / "recovery_manual_001/events.jsonl").write_text("{}\n")
    monkeypatch.setattr(module, "__file__", str(script))
    with pytest.raises(SystemExit, match="Most recent manual run has no event log"):
        module.main(["--latest"])
