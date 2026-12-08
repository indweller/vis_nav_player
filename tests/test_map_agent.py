"""MapAgent on a tiny recorded maze (conftest.tiny_maze): no error, and a CHECKIN at the end.
Needs the simulator's texture pack and data/floor_mask.npz, and is skipped without them."""

from __future__ import annotations

import math
from collections import deque
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from conftest import SEED
from map_agent import Config, MapAgent
from vis_nav_sdk import run

MAX_STEPS = 60


@pytest.mark.parametrize("override", [None, (0.0, 0.0, 0.0)])
def test_reaches_checkin(tiny_maze, override):
    agent = MapAgent(tiny_maze, goal_override=override)
    result = run(
        agent,
        f"local:{SEED}",
        viewer=False,
        quiet=True,
        check=False,
        confirm=False,
        browser=False,
        motion_noise=False,
        max_steps=MAX_STEPS,
    )
    assert result is not None
    assert agent.checkin_reason in ("low_steps", "homed", "homing_max")
    assert result.nav_steps <= MAX_STEPS


def test_config_defaults():
    config = Config()
    assert config.align_deg == 5.0
    assert config.link_m == 0.25


def test_steering_bands():
    agent = MapAgent.__new__(MapAgent)
    agent.config = Config(max_turn_ticks=26)
    agent.turn_rate, agent.localiser = 3.4375, SimpleNamespace(turn_rate=lambda: None)
    assert agent._steer(5.0) == ["FORWARD"] * 2
    assert agent._steer(30.0) == ["LEFT"] * 9
    assert agent._steer(-60.0) == ["RIGHT"] * 17
    assert agent._steer(-170.0) == ["RIGHT"] * 26
    agent.config = Config()
    assert agent._steer(30.0) == ["LEFT"] * 3


class Estimate(NamedTuple):
    x: float
    y: float
    yaw: float


def _homing_agent(steps: int = 0, view=None, yaw_deg: float = -20.0):
    """A MapAgent with the state ``_home`` reads, the goal at the origin facing 0 and the estimate
    there facing ``yaw_deg``; ``view`` is the goal view match."""
    agent = MapAgent.__new__(MapAgent)
    agent.config, agent.homing_steps = Config(), steps
    agent.turn_rate, agent.localiser = 3.4375, SimpleNamespace(turn_rate=lambda: None)
    agent.phase, agent.timed_out, agent.view = "align", False, view
    agent.goal = (0.0, 0.0, 0.0)
    agent.update = SimpleNamespace(estimate=Estimate(0.0, 0.0, math.radians(yaw_deg)))
    agent._yaw_to_view0 = lambda image: 0.0
    return agent


def test_homing_timeout_turns_by_the_estimate_before_checking_in():
    agent = _homing_agent(steps=60)
    assert (
        agent._home(SimpleNamespace(image=None)) == ["LEFT"] * 3
    )  # 20 degrees off: turn, don't check in
    assert agent.timed_out
    agent.update.estimate = Estimate(0.0, 0.0, 0.05)  # 2.9 degrees
    assert agent._home(SimpleNamespace(image=None)) == ["CHECKIN"]
    assert agent.checkin_reason == "homing_max"


def test_alignment_tolerance_is_five_degrees_with_or_without_a_view():
    for view in (None, (0, 6.0)):
        agent = _homing_agent(view=view, yaw_deg=-6.0)
        assert agent._home(SimpleNamespace(image=None))[0] == "LEFT"
    agent = _homing_agent(view=(0, 4.0), yaw_deg=-4.0)
    assert agent._home(SimpleNamespace(image=None)) == ["CHECKIN"]


def test_test_local_never_reaches_the_session(tiny_maze, monkeypatch, capsys):
    import map_agent

    def refuse(*args, **kwargs):
        raise AssertionError("the SDK's session code was reached")

    monkeypatch.setattr(map_agent, "run", refuse)
    monkeypatch.setattr(map_agent.MapAgent, "setup", refuse)
    monkeypatch.setattr(map_agent.cli, "challenge", refuse)
    monkeypatch.setattr(map_agent.cli, "run_options", refuse)
    map_agent.main(["--test-local", "--data", str(tiny_maze)])
    out = capsys.readouterr().out
    for stage in ("map load/build", "motion calibration", "planner", "find_goal"):
        assert stage in out
    assert "frames per route:" in out and "goal pose:" in out and "motion per action" in out


def test_homing_turns_by_the_estimate_not_the_view():
    agent = _homing_agent(view=(0, 0.0))  # the view says aligned; the estimate is 20 deg off
    assert agent._home(SimpleNamespace(image=None))[0] == "LEFT"


def test_run_log_is_written_in_the_replay_format(tiny_maze, tmp_path):
    import json

    import cv2

    agent = MapAgent(tiny_maze, goal_override=(0.0, 0.0, 0.0), log_root=tmp_path)
    run(
        agent,
        f"local:{SEED}",
        viewer=False,
        quiet=True,
        check=False,
        confirm=False,
        browser=False,
        motion_noise=False,
        max_steps=MAX_STEPS,
    )
    (log,) = tmp_path.iterdir()
    rows = [json.loads(line) for line in (log / "events.jsonl").read_text().splitlines()]
    assert rows and rows[-1]["returned_action"] == "CHECKIN"
    assert [r["index"] for r in rows] == list(range(len(rows)))
    for key in ("controller_mode", "estimated_pose_xyyaw_rad", "localization_status", "vo_source"):
        assert key in rows[0]
    assert cv2.imread(str(log / rows[-1]["image"])) is not None


def test_homing_approaches_the_position_before_aligning():
    agent = _homing_agent(yaw_deg=-20.0)
    agent.phase = "approach"
    agent.update.estimate = Estimate(-0.2, 0.0, 0.0)  # 0.2 m behind the goal, facing it
    assert agent._home(SimpleNamespace(image=None)) == ["FORWARD"]
    assert agent.phase == "approach"
    agent.update.estimate = Estimate(-0.04, 0.0, math.radians(-20))  # within offset_m
    assert agent._home(SimpleNamespace(image=None)) == ["LEFT"] * 3  # turns to the goal's yaw
    assert agent.phase == "align"


def test_homing_aligns_once_and_reapproaches_only_past_twice_the_offset():
    agent = _homing_agent(yaw_deg=-20.0)
    agent.phase = "align"
    agent.update.estimate = Estimate(-0.08, 0.0, math.radians(-20))  # 0.08 m: over offset_m only
    assert agent._home(SimpleNamespace(image=None))[0] == "LEFT"  # still aligning
    assert agent.phase == "align"
    agent.update.estimate = Estimate(-0.12, 0.0, math.radians(-20))  # drifted over 2 x offset_m
    assert agent._home(SimpleNamespace(image=None)) == ["LEFT"]  # one tick toward the position
    assert agent.phase == "approach"


def test_stall_recovery_flag():
    import argparse

    from map_agent import add_config_arguments, config_from

    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    assert config_from(parser.parse_args([])).stall_recovery
    assert not config_from(parser.parse_args(["--no-stall-recovery"])).stall_recovery


def recovering_agent(calls):
    import numpy as np

    agent = MapAgent.__new__(MapAgent)
    agent.config, agent.turn_rate, agent.tick, agent.recoveries = Config(), 3.4375, 7, []
    agent.recovery_places = []
    agent.blocked = deque([True] * 3, maxlen=4)
    agent.navigator = SimpleNamespace(
        edge=lambda pose: (4, 5), block=lambda pose: calls.append(("block", pose))
    )
    agent.localiser = SimpleNamespace(
        turn_rate=lambda: None,
        floor=lambda image: np.ones(image.shape[:2], bool) * (np.arange(image.shape[1]) >= 4),
    )  # floor on the right half of the nose only: the wall is on the left
    agent.update = SimpleNamespace(estimate=Estimate(0.0, 0.0, 0.0))
    return agent


def test_the_first_recovery_blocks_no_edge():
    import numpy as np

    calls = []
    agent = recovering_agent(calls)
    action, _ = agent._recover(np.zeros((240, 320, 3), np.uint8), "no_floor")
    assert action.name == "BACKWARD"
    assert agent.queue == ["BACKWARD"] * 2 + ["RIGHT"] * 13  # away from the left wall, 45 degrees
    assert agent.recoveries == [(7, "no_floor", False)] and agent.replan_pending
    assert agent.recovery_blocked is False and calls == []


def test_a_repeat_on_the_same_edge_or_nearby_blocks_it():
    import numpy as np

    image = np.zeros((240, 320, 3), np.uint8)
    for edge, pose in [((4, 5), Estimate(2.0, 2.0, 0.0)), ((6, 7), Estimate(0.2, 0.0, 0.0))]:
        calls = []
        agent = recovering_agent(calls)
        agent._recover(image, "no_motion")
        agent.tick = 107
        agent.navigator.edge = lambda pose, edge=edge: edge
        agent.update = SimpleNamespace(estimate=pose)
        agent._recover(image, "no_motion")  # the same edge (far), or another edge 0.2 m away
        assert [r[2] for r in agent.recoveries] == [False, True] and len(calls) == 1
    calls = []
    agent = recovering_agent(calls)
    agent._recover(image, "no_motion")
    agent.tick = 400  # over 300 ticks later
    agent._recover(image, "no_motion")
    assert [r[2] for r in agent.recoveries] == [False, False] and calls == []


def test_recoveries_are_capped_per_window():
    agent = MapAgent.__new__(MapAgent)
    agent.config, agent.homing, agent.queue, agent.replan_pending = Config(), False, [], False
    agent.mode = "nav"
    agent.tick, agent.blocked, agent.last, agent.guarded = (
        300,
        deque([True, True]),
        "FORWARD",
        False,
    )
    agent.recoveries, agent.recovered, agent.view = (
        [(t, "no_motion") for t in (150, 200, 250, 280, 290)],
        None,
        None,
    )
    estimate = Estimate(0.0, 0.0, 0.0)
    agent.navigator = SimpleNamespace(update=lambda image, last: SimpleNamespace(estimate=estimate))
    agent._blocked = lambda image: "no_motion"
    agent._decide = lambda obs: ("nav", ["FORWARD"])
    agent._move = lambda name, obs: (name, 1)
    agent._recover = lambda *args: pytest.fail("a sixth recovery within 200 ticks")
    obs = SimpleNamespace(image=None, steps_left=10_000)
    agent._act(obs)  # the third blocked tick, five recoveries in the last 200 ticks
    assert agent.recovered == "capped" and agent.replan_pending and not agent.blocked
    assert len(agent.recoveries) == 5


@pytest.mark.slow
@pytest.mark.parametrize("start", ["wall", "angled"])
def test_forced_stall_recovers_and_reaches_the_goal(start):
    """Seed-10 maze, goal 2: the robot is driven into a wall by scripted ticks and handed over
    to MapAgent (eval_dev_like.py --stall-start). Needs the cached data/eval/dev_like/10-c1."""
    import csv
    import subprocess
    import sys

    from paths import ROOT

    if not (ROOT / "data" / "eval" / "dev_like" / "10-c1").exists():
        pytest.skip("no data/eval/dev_like/10-c1 (run eval_dev_like.py --seed 10 first)")
    tag = f"stall-test-{start}"
    command = [
        sys.executable, str(ROOT / "source" / "eval" / "eval_dev_like.py"),
        "--seed", "10", "--maze-size", "31", "--routes", "3", "--capture-every", "1",
        "--goals", "10", "--only", "2", "--stall-start", start, "--tag", tag,
        "--agent-args", "--link-m 0.25",
    ]  # fmt: skip
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    with (ROOT / "results" / "eval" / "dev_like" / f"10-{tag}" / "runs.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert int(row["recoveries"]) >= 1
    assert row["success"] in ("1", "True")


def test_blocked_ticks_are_not_counted_while_a_guard_queue_runs():
    agent = MapAgent.__new__(MapAgent)
    agent.config, agent.homing, agent.queue, agent.replan_pending = Config(), False, ["LEFT"], False
    agent.mode, agent.tick, agent.blocked, agent.last, agent.guarded = (
        "guard",
        9,
        deque([True, True]),
        "FORWARD",
        False,
    )
    agent.recoveries, agent.recovered, agent.view = [], None, None
    agent.navigator = SimpleNamespace(
        update=lambda image, last: SimpleNamespace(estimate=Estimate(0.0, 0.0, 0.0))
    )
    agent._blocked = lambda image: "no_motion"
    agent._move = lambda name, obs: (name, 1)
    agent._recover = lambda *args: pytest.fail("recovery while a guard queue is running")
    agent._act(SimpleNamespace(image=None, steps_left=10_000))
    assert not agent.blocked


def test_three_of_the_last_four_forward_ticks_make_a_stall():
    agent = MapAgent.__new__(MapAgent)
    agent.config, agent.homing, agent.queue, agent.replan_pending = Config(), False, [], False
    agent.mode, agent.tick, agent.guarded, agent.recoveries = "nav", 0, False, []
    agent.blocked, agent.recovered, agent.view, agent.last = deque(maxlen=4), None, None, "FORWARD"
    agent.navigator = SimpleNamespace(
        update=lambda image, last: SimpleNamespace(estimate=Estimate(0.0, 0.0, 0.0))
    )
    agent._move = lambda name, obs: (name, 1)
    agent._decide = lambda obs: ("nav", ["FORWARD"])
    agent._recover = lambda image, reason: calls.append(reason) or (None, 1)
    calls: list[str] = []
    obs = SimpleNamespace(image=None, steps_left=10_000)
    for last, blocked in [("FORWARD", True), ("FORWARD", False), ("LEFT", None), ("FORWARD", True)]:
        agent.last = last
        agent._blocked = lambda image, blocked=blocked: "no_motion" if blocked else None
        agent._act(obs)
    assert calls == []  # 2 of 3 so far; the turn neither counted nor reset
    agent.last, agent._blocked = "FORWARD", lambda image: "no_motion"
    agent._act(obs)  # blocked, free, blocked, blocked: 3 of the last 4
    assert calls == ["no_motion"]
