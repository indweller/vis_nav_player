"""SDK-compatible managed agent for the single hosted controller."""

from __future__ import annotations

import contextlib

from control import ManualArbiter
from hosted_pygame_bridge import Controls
from vis_nav_sdk import Action


class ManagedAgent:
    """Connect the sole arbiter to a display without introducing a second controller.

    This adapter is not a launch authorization: transport ambiguity, logging of
    repeated WAIT observations, and an operator fallback still need integration tests.
    """

    def __init__(self, agent, display, dashboard=None, operator=None):
        self.agent = agent
        self.display = display
        self.arbiter = ManualArbiter(agent)
        self.viewer = None
        self.dashboard = dashboard
        self.operator = operator
        self.live = True
        self.last_acknowledged = None

    def setup(self, info):
        self.live = str(info.session_id) != "preflight"
        if self.live and self.operator is not None:
            self.operator.setup(info)
        self.agent.setup(info)
        self.arbiter = ManualArbiter(self.agent)
        self.last_acknowledged = None

    def act(self, obs):
        if not self.live:
            return self.agent.act(obs)
        operator = self.operator
        if operator is not None and operator.abort_requested:
            return Action.QUIT, 1
        if operator is not None and operator.cutoff is None:
            decision = self.arbiter._hold("no reliable session timeout")
            operator.hold_notice(self.arbiter.hold_reason)
            return decision
        if (
            operator is not None
            and self.arbiter.last_step is None
            and self.arbiter.mode != "hold"
            and operator.cutoff_reached()
        ):
            decision = self.arbiter._hold("conservative cutoff already reached before movement")
            operator.hold_notice(self.arbiter.hold_reason)
            return decision
        if operator is not None and self.arbiter.mode == "hold" and operator.cutoff_reached():
            operator.abort_requested = True
            operator.abort_reason = "conservative_hold_cutoff"
            print(
                "HOLD cutoff reached: requesting SDK abort; server outcome unconfirmed.", flush=True
            )
            return Action.QUIT, 1
        if operator is not None and operator.locked_reason:
            decision = self.arbiter._hold(operator.locked_reason)
            operator.hold_notice(self.arbiter.hold_reason)
            return decision
        try:
            controls = self.display.poll()
        except Exception:
            controls = Controls(alive=False, fresh=False)
        if self.arbiter.expected_step is not None and obs.step == self.arbiter.expected_step:
            self.last_acknowledged = self.agent.last
        decision = self.arbiter.act(obs, controls)
        if operator is not None:
            if self.arbiter.mode == "hold":
                operator.hold_notice(self.arbiter.hold_reason)
            else:
                operator.reset_notice()
        if self.dashboard is not None:
            with contextlib.suppress(Exception):
                self.dashboard.observe(
                    obs,
                    self.agent,
                    self.arbiter.mode,
                    decision,
                    acknowledged=self.last_acknowledged,
                )
        return decision

    def finish(self, result):
        return self.agent.finish(result)

    def hud(self):
        return [f"ownership {self.arbiter.mode}", *self.agent.hud()]

    def panel(self):
        return self.agent.panel()
