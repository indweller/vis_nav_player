"""Read-only replay audit of the three recorded hosted runs; no SDK session."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from geometry import OCCUPIED_LOG_ODDS
from hosted_pygame_bridge import EstimatedMapRenderer, render_snapshot

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("VIS_NAV_RECORDINGS", ""))
PREVIEW = ROOT / "results/hosted_manual/preview"
OUTPUT = ROOT / "results/hosted_manual/replay"
NAMES = [
    "C_manual_20261208T042300Z_f3c68b04",
    "C_manual_20261208T044344Z_764bb017",
    "C_manual_20261208T044545Z_15a8a891",
]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(PREVIEW / "occupancy_grid.npz") as g:
        grid = SimpleNamespace(
            occupied=lambda: walls,
            origin=g["origin"].copy(),
            res=float(g["res"]),
        )
        walls = g["log_odds"].copy() >= OCCUPIED_LOG_ODDS
    with np.load(PREVIEW / "exploration_trajectories.npz") as r:
        routes = [r[k].copy() for k in sorted(r.files)]
    renderer = EstimatedMapRenderer(grid, exploration=routes)
    summaries = []
    for name in NAMES:
        folder = RUNS / name
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        events = [event for event in events if event.get("event") == "observation"]
        history, path = [], None
        replans = 0
        frame = None
        for sequence, event in enumerate(events):
            assert event["sequence"] == sequence
            assert event["index"] == sequence
            assert event["image"] == f"images/{sequence:06d}.png"
            frame = cv2.imread(str(folder / event["image"]))
            assert frame is not None and frame.size, event["image"]
            pose = event["estimated_pose_xyyaw_rad"]
            if pose is not None:
                history.append(pose)
            if event.get("path") is not None:
                path = event["path"]
                replans += 1
        assert events and path is not None
        last = events[-1]
        picture = renderer.render(
            estimate=last["estimated_pose_xyyaw_rad"],
            goal=last["estimated_goal_xyyaw_rad"],
            path=path,
            waypoint=last["waypoint"],
            history=history,
        )
        result = render_snapshot(
            frame,
            picture,
            lines=(
                f"Recorded hosted run: {name}",
                "Past exploration: muted colors | current plan: magenta | estimated travel: orange",
                f"Observation {last['index']} | last returned action {last['returned_action']}",
                f"Pose {last['estimated_pose_xyyaw_rad']} | uncertainty {last['sigma_m']} m",
                f"Replans {replans} | lost {last['lost']} | guard {last['wall_guard']}",
                "Recorded estimate only; map is hit-only and unmarked cells are unknown.",
            ),
        )
        target = OUTPUT / f"{name}.png"
        if not cv2.imwrite(str(target), result):
            raise OSError(f"Cannot save {target}")
        summaries.append(
            {
                "run": name,
                "observations": len(events),
                "decoded_frames": len(events),
                "replans_with_path": replans,
                "history_points": len(history),
                "final_observation": last["index"],
                "snapshot": str(target),
            }
        )
    (OUTPUT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
