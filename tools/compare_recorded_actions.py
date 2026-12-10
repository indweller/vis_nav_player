"""Compare source trees on the same recorded frames and a private cache; offline only."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

WORKER = r"""
import inspect, json, os, socket, sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import cv2
import geometry, map_agent, mapping
from vis_nav_sdk.session import Observation
root, data, frames, out, count = sys.argv[1:]
data = Path(data)
os.environ['VIS_NAV_OFFLINE_EXPERIMENT'] = '1'
def forbidden(*a, **k): raise RuntimeError('network or cache rebuilding forbidden')
with (patch.object(socket.socket, 'connect', forbidden),
      patch.object(mapping,'build',forbidden),
      patch.object(mapping,'calibrate',forbidden)):
    cv2.setRNGSeed(7)
    accepts_solver = 'solver' in inspect.signature(map_agent.MapAgent).parameters
    kwargs = {'solver':'gtsam'} if accepts_solver else {}
    agent=map_agent.MapAgent(data, **kwargs)
    info=NS(session_id='offline-replay',camera=NS(**geometry.CAMERA),challenge={'id':'8869523a7415'},targets=map_agent.goal_views(data))
    agent.setup(info)
    trace=[]
    for i in range(int(count)):
        image=cv2.imread(str(Path(frames)/f'{i:06d}.png'))
        if image is None: raise RuntimeError(f'Missing observation {i}')
        cv2.setRNGSeed(1000+i)
        action=agent.act(Observation(image,i,100000-i))
        trace.append([int(action[0]),action[1],*[float(v) for v in agent.update.estimate[:3]]])
    Path(out).write_text(json.dumps(trace))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--recording", type=Path, required=True, help="Directory containing recorded images/"
    )
    parser.add_argument("--frames", type=int, default=40)
    args = parser.parse_args()
    current = Path(__file__).resolve().parents[1]
    traces = []
    with tempfile.TemporaryDirectory(prefix="action-parity-") as temp:
        for i, root in enumerate([args.reference_root.resolve(), current]):
            output = Path(temp) / f"{i}.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(root / "source"),
                    str(root / "tools/hosted_manual"),
                    str(root / "tools/recovery_checkpoint"),
                ]
            )
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    WORKER,
                    str(root),
                    str(args.data.resolve()),
                    str((args.recording / "images").resolve()),
                    str(output),
                    str(args.frames),
                ],
                cwd=root,
                env=env,
                check=True,
            )
            traces.append(json.loads(output.read_text()))
    if traces[0] != traces[1]:
        diffs = [i for i, (a, b) in enumerate(zip(*traces, strict=True)) if a != b]
        raise SystemExit(f"Action/pose mismatch at observation indices: {diffs}")
    print(
        json.dumps(
            {
                "observations": args.frames,
                "identical_actions_and_estimated_poses": True,
                "network": "blocked",
            }
        )
    )


if __name__ == "__main__":
    main()
