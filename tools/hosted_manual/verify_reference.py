"""Compare real Recovery C and the integrated arbiter offline on a private cache copy."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import geometry
import map_agent
import numpy as np
from hosted_pygame_bridge import Controls
from managed_agent import ManagedAgent
from prepare_run import create_run, digest
from vis_nav_sdk.session import Observation


def main():
    os.environ["VIS_NAV_OFFLINE_EXPERIMENT"] = "1"
    root = Path(__file__).resolve().parents[2]
    run, data = create_run(root, "recovery", label="integration_offline")
    manifest = json.loads((run / "run_manifest.json").read_text())
    info = NS(
        session_id="offline-fake",
        camera=NS(**geometry.CAMERA),
        challenge={"id": "fa948e96c322"},
        targets=map_agent.goal_views(data),
    )
    frames = [cv2.imread(str(data / "traj_0" / f"{i}.jpg")) for i in range(40)]
    if any(frame is None for frame in frames):
        raise RuntimeError("Missing exploration frame")
    traces = []
    for wrapped in (False, True):
        cv2.setRNGSeed(7)
        agent = map_agent.MapAgent(data)
        runner = (
            ManagedAgent(agent, NS(poll=lambda: Controls(alive=False, fresh=False)))
            if wrapped
            else agent
        )
        runner.setup(info)
        trace = []
        for i, frame in enumerate(frames):
            cv2.setRNGSeed(1000 + i)
            action = runner.act(Observation(frame, i, 1000 - i))
            trace.append([int(action[0]), action[1], *agent.update.estimate[:3]])
        traces.append(trace)
        del runner, agent
        gc.collect()
    if not np.allclose(traces[0], traces[1], atol=0, rtol=0):
        raise AssertionError("Integrated autonomy differs from Recovery C")
    for name, sha in manifest["cache_sha256"].items():
        if digest(data / name) != sha:
            raise AssertionError(f"Private cache changed: {name}")
    result = {
        "frames": len(frames),
        "identical_actions_and_poses": True,
        "private_cache_hashes_unchanged": True,
        "data": str(data),
        "run": str(run),
    }
    (run / "integrated_autonomy_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
