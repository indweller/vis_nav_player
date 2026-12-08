"""MapAgent on a tiny recorded maze (conftest.tiny_maze): no error, and a CHECKIN at the end.
Needs the simulator's texture pack and data/floor_mask.npz, and is skipped without them."""

from __future__ import annotations

import math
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
