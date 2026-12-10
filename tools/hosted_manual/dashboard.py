"""Estimated-only local dashboard, rendered asynchronously from session observations."""

from __future__ import annotations

import contextlib
import queue
import threading

from hosted_pygame_bridge import EstimatedMapRenderer, render_snapshot


class Dashboard:
    def __init__(self, display, grid, exploration=()):
        self.display = display
        self.renderer = EstimatedMapRenderer(grid, exploration=exploration)
        self.frames = queue.Queue(maxsize=1)
        self.history = []
        self.history_lock = threading.Lock()
        self.last_step = None
        self.last_path = None
        threading.Thread(target=self._render, daemon=True).start()

    def observe(self, obs, agent, ownership, decision, *, acknowledged=None):
        """Offer passive snapshots after a decision; GUI errors never reach the agent."""
        try:
            update = agent.update
            estimate = None if update is None else update.estimate
            pose = None if estimate is None else tuple(estimate[:3])
            with self.history_lock:
                if pose is not None and obs.step != self.last_step:
                    self.history.append(pose)
                    self.last_step = obs.step
                history_count = len(self.history)
            if update is not None:
                self.last_path = None if update.path is None else update.path.waypoints.copy()
            loc = agent.localiser
            event = {
                "image": obs.image.copy(),
                "pose": pose,
                "goal": agent.goal,
                "path": self.last_path,
                "waypoint": None if update is None else update.waypoint,
                "history_count": history_count,
                "lines": (
                    f"Control: {ownership} | last acknowledged: {acknowledged} | "
                    f"next: {decision[0]}",
                    f"Pose: {pose} | sigma: {getattr(estimate, 'sigma_m', None)} | "
                    f"lost: {getattr(estimate, 'lost', None)}",
                    f"VO: {getattr(loc, 'last_vo', None)} | source: {getattr(loc, 'source', None)}",
                    f"Fix: {getattr(estimate, 'status', None)} | "
                    f"rejected: {getattr(estimate, 'rejected', None)}",
                    f"Wall guard: {agent.guarded} | stall: {agent.stall_forwards} | "
                    f"recovery: {agent.stall_recoveries}",
                    "Past exploration: muted | current plan: magenta | estimated travel: orange",
                    "M: manual; arrows: drive; A: resume auto. Viewer loss in manual: HOLD.",
                ),
            }
            try:
                self.frames.put_nowait(event)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self.frames.get_nowait()
                with contextlib.suppress(queue.Full):
                    self.frames.put_nowait(event)
        except Exception:
            # Display is observational and must not change the navigation decision.
            return

    def _render(self):
        while True:
            event = self.frames.get()
            if event is None:
                return
            try:
                with self.history_lock:
                    history = tuple(self.history[: event["history_count"]])
                image = self.renderer.render(
                    estimate=event["pose"],
                    goal=event["goal"],
                    path=event["path"],
                    waypoint=event["waypoint"],
                    history=history,
                )
                self.display.offer(render_snapshot(event["image"], image, lines=event["lines"]))
            except Exception:
                pass
