"""Experimental, SDK-compatible control arbiter; no network or simulator access.

This module does not enable a hosted launcher. A caller must establish challenge,
transport, timeout and operator-fallback safety independently before using it.
"""

from __future__ import annotations

from navigator import Update
from vis_nav_sdk import Action

WAIT = (Action.IDLE, 0)
ARROWS = {"up": "FORWARD", "down": "BACKWARD", "left": "LEFT", "right": "RIGHT"}


class ManualArbiter:
    """Sole action producer for an already constructed Recovery C agent.

    A repeated observation after a movement is ambiguous: enter an unrecoverable
    transport hold rather than replaying the action or updating localization twice.
    GUI requests are edge-triggered; losing a manual display requires a new M.
    """

    def __init__(self, agent):
        self.agent = agent
        self.mode = "auto"
        self.last_step = None
        self.expected_step = None
        self.processed_step = None
        self.transport_uncertain = False
        self.require_release = False
        self.hold_reason = None
        self.history = []

    def _hold(self, reason):
        self.mode = "hold"
        self.hold_reason = reason
        self.agent.queue = []
        self.history.append(("hold", reason))
        return WAIT

    def _update_once(self, obs):
        if self.processed_step == obs.step:
            return
        a = self.agent
        if a.navigator is None:
            estimate = a.localiser.step(obs.image, a.last)
            a.update = Update(estimate, None, None, None)
        else:
            a.update = a.navigator.update(obs.image, a.last)
        a.last = None
        self.processed_step = obs.step

    def _emit(self, action, obs):
        code, repeat = action
        if repeat != 1:
            raise ValueError("only one movement or terminal action is allowed per observation")
        if code not in (Action.QUIT, Action.CHECKIN):
            self.expected_step = obs.step + 1
        self.last_step = obs.step
        return action

    def act(self, obs, controls):
        """controls has `fresh`, `alive`, `pulses` and `keys`; keys are requests only."""
        awaiting = self.expected_step is not None
        if awaiting:
            if obs.step != self.expected_step:
                self.transport_uncertain = True
                return self._hold("ambiguous action acknowledgement")
            self.expected_step = None
        if not awaiting and self.last_step is not None and obs.step != self.last_step:
            self.transport_uncertain = True
            return self._hold("unexpected observation change without an action")
        self.last_step = obs.step
        if self.transport_uncertain:
            return WAIT
        good = controls.alive and controls.fresh
        pulses = controls.pulses if good else frozenset()
        if self.mode == "manual" and not good:
            self._update_once(obs)
            return self._hold("manual viewer disconnected or stale; explicit rearm required")
        if self.mode == "hold":
            if "m" not in pulses:
                return WAIT
            self.mode = "manual"
            self.hold_reason = None
            self.require_release = any(key in controls.keys for key in ARROWS)
            self.history.append(("manual", "explicit rearm"))
            return WAIT
        elif self.mode == "auto" and "m" in pulses:
            self._update_once(obs)
            self.agent.queue = []
            self.mode = "manual"
            self.require_release = any(key in controls.keys for key in ARROWS)
            self.history.append(("manual", "takeover"))
            return WAIT
        if self.mode == "manual":
            self._update_once(obs)
            if self.require_release:
                if not any(key in controls.keys for key in ARROWS):
                    self.require_release = False
                return WAIT
            if "a" in pulses:
                a = self.agent
                a.queue = []
                a.stall_forwards = 0
                a.replan_pending = False
                if a.navigator is not None:
                    a.navigator.path = None
                    a.update = a.navigator.update(obs.image, None, estimate=a.update.estimate)
                    if a.update.path is None:
                        return self._hold("replan failed")
                self.mode = "auto"
                self.history.append(("auto", "replanned"))
                # The current observation has already been localized. Continue
                # from that state instead of calling act() and localizing twice.
                if obs.steps_left < 5:
                    return self._emit(a._checkin("low_steps"), obs)
                if a.navigator is None:
                    a.mode = "search"
                    return self._emit(a._move("LEFT", obs), obs)
                a.mode, a.queue = a._decide(obs)
                if a.queue == ["CHECKIN"]:
                    return self._emit(a._checkin(a.checkin_reason or "homed"), obs)
                return self._emit(a._move(a.queue.pop(0), obs), obs)
            held = [value for key, value in ARROWS.items() if key in controls.keys]
            if len(held) != 1:
                return WAIT
            action = self.agent._move(held[0], obs)
            self.history.append(("manual_action", held[0]))
            return self._emit(action, obs)
        decision = self.agent.act(obs)
        self.processed_step = obs.step
        if decision[0] == Action.QUIT and self.agent.checkin_reason == "unresolved_stall":
            return self._hold("automatic stall QUIT suppressed; operator intervention needed")
        return self._emit(decision, obs)
