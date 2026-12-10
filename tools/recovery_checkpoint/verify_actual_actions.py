"""Compare actual Variant C actions with passive logging and an offline viewer crash."""

import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import geometry
import map_agent
import numpy as np
from hosted_support import CHALLENGE_ID, EventWriter, ObservedAgent
from isolated_viewer import IsolatedViewer
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry

base = Path("results/41x41_hosted_development_runs")
run = sorted((base / "runs").glob("recovery_offline_*"))[0]
data = (run / "data").resolve()
out = base / "actual_agent_equivalence"
out.mkdir(exist_ok=True)
info = SimpleNamespace(
    session_id="offline-recording",
    camera=SimpleNamespace(**geometry.CAMERA),
    challenge={"id": CHALLENGE_ID, "name": "Development"},
    limits=SimpleNamespace(max_steps=1000, max_repeat=1, attempts_allowed=None, attempts_used=0),
    targets=map_agent.goal_views(data),
)
frames = [cv2.imread(str(data / "traj_0" / f"{i}.jpg")) for i in range(40)]
assert all(frame is not None for frame in frames)
results = []
timings = []
for wrapped in (False, True):
    cv2.setRNGSeed(7)
    agent = map_agent.MapAgent(data)
    viewer = None
    if wrapped:
        observed = ObservedAgent(agent, EventWriter(out))
        observed.setup(info)
        viewer = IsolatedViewer(env_extra={"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"})
        viewer.open()
        viewer.attach(info)
    else:
        agent.setup(info)
        observed = agent
    actions, times = [], []
    for i, frame in enumerate(frames):
        obs = Observation(frame, i, 1000 - i)
        cv2.setRNGSeed(1000 + i)
        started = time.perf_counter()
        if viewer:
            viewer.update(obs, Telemetry(), observed)
            if i == 15:
                viewer.process.kill()
        action = observed.act(obs)
        times.append((time.perf_counter() - started) * 1000)
        actions.append([int(action[0]), action[1], *agent.update.estimate[:3]])
    if viewer:
        observed.finish(None)
        viewer.close()
    results.append(actions)
    timings.append(times)
    del agent, observed
    gc.collect()
assert np.allclose(results[0], results[1], atol=0, rtol=0), "Action or estimated pose changed"
(out / "run_manifest.json").write_text(
    json.dumps({"variant": "recovery", "private_data": str(data)})
)
summary = {
    "frames": len(frames),
    "identical_actions_and_estimates": True,
    "viewer_crashed_at_frame": 15,
    "headless_ms_median": float(np.median(timings[0])),
    "instrumented_ms_median": float(np.median(timings[1])),
    "headless_ms_p95": float(np.percentile(timings[0], 95)),
    "instrumented_ms_p95": float(np.percentile(timings[1], 95)),
}
(out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
