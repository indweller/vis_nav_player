"""Verify offline manual handoff using real Recovery C and private recorded frames."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import cv2
import geometry
import map_agent
from hosted_pygame_bridge import Controls
from managed_agent import ManagedAgent
from vis_nav_sdk import Action
from vis_nav_sdk.session import Observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    output = run / "integrated_real_handoff.json"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    data = run / "data"
    with mock.patch.dict(os.environ, {"VIS_NAV_OFFLINE_EXPERIMENT": "1"}):
        agent = map_agent.MapAgent(data)
    frames = [cv2.imread(str(data / "traj_0" / f"{i}.jpg")) for i in range(3)]
    assert all(frame is not None for frame in frames)
    info = NS(
        session_id="offline-fake",
        camera=NS(**geometry.CAMERA),
        challenge={"id": "fa948e96c322"},
        targets=map_agent.goal_views(data),
    )

    class Display:
        value = Controls(alive=True, fresh=True)

        def poll(self):
            return self.value

    display = Display()
    managed = ManagedAgent(agent, display)
    managed.setup(info)
    agent.queue = ["LEFT", "FORWARD"]
    obs = [Observation(frame, i, 1000 - i) for i, frame in enumerate(frames)]
    display.value = Controls(pulses=frozenset({"m"}), alive=True, fresh=True)
    assert managed.act(obs[0]) == (Action.IDLE, 0) and agent.queue == []
    ticks = [agent.localiser.ticks]
    display.value = Controls(keys=frozenset({"up"}), alive=True, fresh=True)
    first = managed.act(obs[0])
    assert first[0] in (Action.FORWARD, Action.BACKWARD)
    ticks.append(agent.localiser.ticks)
    display.value = Controls(keys=frozenset({"left"}), alive=True, fresh=True)
    second = managed.act(obs[1])
    assert second == (Action.LEFT, 1)
    ticks.append(agent.localiser.ticks)
    display.value = Controls(alive=False, fresh=False)
    assert managed.act(obs[2]) == (Action.IDLE, 0) and managed.arbiter.mode == "hold"
    ticks.append(agent.localiser.ticks)
    display.value = Controls(alive=True, fresh=True)
    assert managed.act(obs[2]) == (Action.IDLE, 0) and managed.arbiter.mode == "hold"
    display.value = Controls(pulses=frozenset({"m"}), alive=True, fresh=True)
    assert managed.act(obs[2]) == (Action.IDLE, 0)
    display.value = Controls(pulses=frozenset({"a"}), alive=True, fresh=True)
    resumed = managed.act(obs[2])
    ticks.append(agent.localiser.ticks)
    assert ticks == [1, 1, 2, 3, 3], ticks
    assert managed.arbiter.mode == "auto" and agent.navigator.path is not None
    result = {
        "status": "passed",
        "localizer_ticks": ticks,
        "first_manual_action": first[0].name,
        "second_manual_action": second[0].name,
        "resumed_action": resumed[0].name,
        "replanned": True,
        "note": "Recorded frames test action accounting; they are not a closed-loop run.",
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
