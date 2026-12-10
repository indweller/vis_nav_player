"""Offline display process tests; dummy video driver, no network or simulator."""

import time

import numpy as np
from display import RestartableDisplay


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_display_crash_restart_and_fresh_controls(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    display = RestartableDisplay()
    try:
        assert display.restart()
        assert wait_for(lambda: display.poll().fresh)
        old = display._bridge.process
        display.offer(np.zeros((678, 1180, 3), dtype=np.uint8))
        old.kill()
        assert wait_for(lambda: not display.poll().alive)
        assert display.restart()
        assert wait_for(lambda: display.poll().fresh)
        assert display._bridge.process.pid != old.pid
        status = display.poll()
        assert status.keys == status.pulses == frozenset()
    finally:
        display.close()


def test_freeze_is_stale_then_recovers_only_as_display(monkeypatch):
    import os
    import signal

    from control import WAIT, ManualArbiter
    from test_control import Agent, controls, observation

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    display = RestartableDisplay()
    process = None
    try:
        assert display.restart()
        assert wait_for(lambda: display.poll().fresh)
        arbiter = ManualArbiter(Agent())
        assert arbiter.act(observation(0), controls(pulses=("m",))) == WAIT
        process = display._bridge.process
        os.kill(process.pid, signal.SIGSTOP)
        assert wait_for(lambda: not display.poll().fresh, timeout=3)
        assert arbiter.act(observation(0), display.poll()) == WAIT
        assert arbiter.mode == "hold"
        os.kill(process.pid, signal.SIGCONT)
        assert wait_for(lambda: display.poll().fresh)
        assert not display.poll().pulses
        assert arbiter.act(observation(0), display.poll()) == WAIT
        assert arbiter.mode == "hold"
        assert arbiter.act(observation(0), controls(pulses=("m",))) == WAIT
        assert arbiter.mode == "manual"
    finally:
        if process and process.poll() is None:
            os.kill(process.pid, signal.SIGCONT)
        display.close()


def test_dashboard_retains_travel_when_route_replans():
    from types import SimpleNamespace as NS

    from dashboard import Dashboard

    class Display:
        def __init__(self):
            self.images = []

        def offer(self, image):
            self.images.append(image)

    display = Display()
    grid = NS(occupied=lambda: np.zeros((5, 5), bool), origin=(0, 0), res=0.1)
    view = Dashboard(display, grid)
    estimate = (0.1, 0.1, 0.0)
    path = NS(waypoints=np.array([[0, 0, 0], [0.3, 0.3, 0]]))
    update = NS(estimate=estimate, path=path, waypoint=(0.3, 0.3, 0))
    agent = NS(
        update=update,
        goal=(0.4, 0.4, 0),
        localiser=NS(),
        queue=[],
        guarded=False,
        stall_forwards=0,
        stall_recoveries=0,
    )
    image = np.zeros((12, 12, 3), np.uint8)
    view.observe(NS(step=0, image=image), agent, "auto", (1, 1))
    update.estimate = (0.2, 0.1, 0)
    update.path = NS(waypoints=np.array([[0.2, 0.1, 0], [0.4, 0.4, 0]]))
    view.observe(NS(step=1, image=image), agent, "auto", (1, 1))
    assert wait_for(lambda: bool(display.images))
    assert view.history == [(0.1, 0.1, 0), (0.2, 0.1, 0)]
    assert np.array_equal(view.last_path, update.path.waypoints)


def test_offline_both_viewer_processes_can_run_together(monkeypatch):
    from types import SimpleNamespace as NS

    from isolated_viewer import IsolatedViewer
    from vis_nav_sdk.session import Observation
    from vis_nav_sdk.telemetry import Telemetry

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    local = RestartableDisplay()
    official = IsolatedViewer(env_extra={"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"})
    try:
        assert local.restart()
        assert wait_for(lambda: local.poll().fresh)
        official.open()
        info = NS(
            camera=NS(width=32, height=24),
            challenge={"name": "offline fake"},
            limits=NS(attempts_allowed=None, attempts_used=0, max_steps=10),
            session_id="offline",
            targets=[np.zeros((24, 32, 3), np.uint8) for _ in range(4)],
        )
        official.attach(info)
        image = np.zeros((24, 32, 3), np.uint8)
        official.update(Observation(image, 0, 10), Telemetry(), NS(hud=lambda: ["offline"]))
        local.offer(np.zeros((678, 1180, 3), np.uint8))
        assert official.rendered.wait(8)
        assert local.poll().alive
        local._bridge.process.kill()
        assert wait_for(lambda: not local.poll().alive)
        assert official.state == "ready" and not official.closed
    finally:
        local.close()
        official.close()
