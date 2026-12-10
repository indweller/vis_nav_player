import math
from types import SimpleNamespace

import pytest
from map_agent import MapAgent
from vis_nav_sdk import Action


def controller():
    agent = MapAgent.__new__(MapAgent)
    agent.stall_forwards = agent.stall_recoveries = agent.stall_moving = 0
    agent.recovery_events = []
    agent.localiser = SimpleNamespace(last_vo=(0.001, 0.0, 0.0), grey_diff=0.5, ticks=1)
    return agent


def test_stall_detection_uses_consecutive_forward_with_two_signals():
    agent = controller()
    assert not any(agent._progress_recovery("FORWARD") for _ in range(19))
    assert agent._progress_recovery("FORWARD")
    assert agent.stall_recoveries == 1
    assert not agent._progress_recovery("LEFT")
    assert agent.stall_forwards == 0


def test_missing_vo_or_visible_progress_cannot_trigger():
    agent = controller()
    agent.localiser.last_vo = None
    assert not any(agent._progress_recovery("FORWARD") for _ in range(100))
    agent.localiser.last_vo = (0.02, 0, 0)
    agent.localiser.grey_diff = 5
    assert not any(agent._progress_recovery("FORWARD") for _ in range(100))
    agent.localiser.grey_diff = math.nan
    assert not agent._progress_recovery("FORWARD")


def test_bounded_attempts_do_not_reset_on_turns():
    agent = controller()
    for expected in range(1, 5):
        for _ in range(19):
            assert not agent._progress_recovery("FORWARD")
        assert agent._progress_recovery("FORWARD")
        assert agent.stall_recoveries == expected
        agent._progress_recovery("LEFT")


def test_abort_is_explicit_and_unscored_after_three_recoveries():
    agent = controller()
    agent.reset()
    agent.localiser = SimpleNamespace(
        last_vo=(0.001, 0, 0), grey_diff=0.5, ticks=100, step=lambda *_: None
    )
    agent.last = "FORWARD"
    agent.stall_forwards = 19
    agent.stall_recoveries = 3
    action, ticks = agent.act(SimpleNamespace(image=None, steps_left=100))
    assert (action, ticks) == (Action.QUIT, 1)
    assert agent.checkin_reason == "unresolved_stall"
    assert agent.queue == []


def test_stale_observations_can_trigger_quit_after_three_issued_sequences():
    agent = controller()
    agent.reset()
    agent.config = SimpleNamespace(guard_m=0.07)
    agent.localiser = SimpleNamespace(last_vo=(0.001, 0.0, 0.0), grey_diff=0.5, ticks=0)

    def update(*_):
        agent.localiser.ticks += 1
        return SimpleNamespace(estimate=None, replan=None, waypoint=None, path=None)

    agent.navigator = SimpleNamespace(update=update, path=None)
    agent._decide = lambda _: ("nav", ["FORWARD"])
    agent._centre_range = lambda: math.inf
    actions = []
    attempts = []
    for _ in range(250):
        before = agent.stall_recoveries
        # The same observation step is deliberately repeated: the current controller
        # does not use step freshness to exclude transport-induced duplicates.
        action, ticks = agent.act(SimpleNamespace(image=None, step=7, steps_left=1000))
        actions.append(action)
        assert ticks == 1
        if agent.stall_recoveries != before:
            attempts.append((len(actions) - 1, agent.stall_recoveries))
        if action == Action.QUIT:
            break
    assert [count for _, count in attempts] == [1, 2, 3, 4]
    for index, count in attempts[:3]:
        turns = Action.LEFT if count % 2 else Action.RIGHT
        assert (
            actions[index : index + 19]
            == [Action.BACKWARD] * 2 + [turns] * 12 + [Action.FORWARD] * 5
        )
    assert actions[-1] == Action.QUIT
    assert all(action != Action.QUIT for action in actions[:-1])
    assert agent.checkin_reason == "unresolved_stall"


def test_wall_guard_can_interrupt_each_recovery_before_quit():
    agent = controller()
    agent.reset()
    agent.config = SimpleNamespace(guard_m=0.07)
    agent.localiser = SimpleNamespace(last_vo=(0.001, 0.0, 0.0), grey_diff=0.5, ticks=0)

    def update(*_):
        agent.localiser.ticks += 1
        return SimpleNamespace(estimate=None, replan=None, waypoint=None, path=None)

    agent.navigator = SimpleNamespace(update=update, path=None)
    agent._decide = lambda _: ("nav", ["FORWARD"])
    # The guard fires at the first forward probe and clears its four queued successors.
    agent._centre_range = lambda: 0.0 if agent.mode == "stall_recovery" else math.inf
    actions = []
    starts = []
    for tick in range(250):
        before = agent.stall_recoveries
        action, _ = agent.act(SimpleNamespace(image=None, step=tick, steps_left=1000))
        actions.append(action)
        if agent.stall_recoveries != before:
            starts.append((len(actions) - 1, agent.stall_recoveries))
        if action == Action.QUIT:
            break
    assert [n for _, n in starts] == [1, 2, 3, 4]
    assert agent.guard_events == 3
    for index, _ in starts[:3]:
        assert actions[index + 14 : index + 16] == [Action.BACKWARD, Action.BACKWARD]
    assert actions[-1] == Action.QUIT


def test_variant_refuses_to_construct_without_offline_opt_in(monkeypatch):
    monkeypatch.delenv("VIS_NAV_OFFLINE_EXPERIMENT", raising=False)
    with pytest.raises(RuntimeError, match="offline experiments"):
        MapAgent("unused")
