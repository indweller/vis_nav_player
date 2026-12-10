"""Replay complete recorded observations through both isolated viewers and dashboard."""

import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from dashboard import Dashboard
from display import RestartableDisplay
from geometry import OCCUPIED_LOG_ODDS
from isolated_viewer import IsolatedViewer
from vis_nav_sdk import Action
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("VIS_NAV_RECORDINGS", ""))
CASES = [
    ("C_manual_20261208T042300Z_f3c68b04", 671),
    ("C_manual_20261208T044344Z_764bb017", 771),
    ("C_manual_20261208T044545Z_15a8a891", 721),
]


class Estimate(list):
    pass


@pytest.mark.parametrize("name,count", CASES)
def test_recorded_observations_drive_both_viewers(monkeypatch, name, count):
    import time

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    preview = ROOT / "results/hosted_manual/preview"
    if (
        not (RUNS / name / "events.jsonl").is_file()
        or not (preview / "occupancy_grid.npz").is_file()
    ):
        pytest.skip("Full historical recordings and preview are not distributed")
    with np.load(preview / "occupancy_grid.npz") as z:
        walls = z["log_odds"] >= OCCUPIED_LOG_ODDS
        grid = NS(occupied=lambda: walls, origin=z["origin"].copy(), res=float(z["res"]))
    with np.load(preview / "exploration_trajectories.npz") as z:
        exploration = [z[k].copy() for k in sorted(z.files)]
    local = RestartableDisplay()
    official = IsolatedViewer(env_extra={"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"})
    try:
        assert local.restart()
        deadline = time.monotonic() + 8
        while not local.poll().fresh and time.monotonic() < deadline:
            time.sleep(0.02)
        assert local.poll().fresh
        official.open()
        info = NS(
            camera=NS(width=320, height=240),
            challenge={"name": "recorded offline"},
            limits=NS(attempts_allowed=None, attempts_used=0, max_steps=100000),
            session_id="recorded",
            targets=[np.zeros((240, 320, 3), np.uint8)] * 4,
        )
        official.attach(info)
        dashboard = Dashboard(local, grid, exploration)
        telemetry = Telemetry()
        view_agent = NS(hud=lambda: ["recorded offline"])
        records = [
            json.loads(line) for line in (RUNS / name / "events.jsonl").read_text().splitlines()
        ]
        records = [event for event in records if event.get("event") == "observation"]
        assert len(records) == count
        path = None
        for seq, event in enumerate(records):
            assert event["sequence"] == event["index"] == seq
            assert event["image"] == f"images/{seq:06d}.png"
            image = cv2.imread(str(RUNS / name / event["image"]))
            assert image is not None
            obs = Observation(image, seq, event["steps_left"])
            if event.get("path") is not None:
                path = NS(waypoints=np.asarray(event["path"]))
            estimate = Estimate(event["estimated_pose_xyyaw_rad"])
            estimate.sigma_m = event["sigma_m"]
            estimate.lost = event["lost"]
            estimate.status = event["localization_status"]
            estimate.rejected = event["rejected"]
            update = NS(estimate=estimate, path=path, waypoint=event["waypoint"])
            agent = NS(
                update=update,
                goal=event["estimated_goal_xyyaw_rad"],
                queue=[],
                guarded=event["wall_guard"],
                stall_forwards=0,
                stall_recoveries=0,
                localiser=NS(source=event["vo_source"], last_vo=None),
            )
            official.update(obs, telemetry, view_agent)
            dashboard.observe(obs, agent, "auto", (getattr(Action, event["returned_action"]), 1))
        assert len(dashboard.history) == count
        assert np.allclose(dashboard.history[-1], records[-1]["estimated_pose_xyyaw_rad"])
        assert np.array_equal(dashboard.last_path, path.waypoints)
        assert official.rendered.wait(8)
        assert local.poll().alive
    finally:
        local.close()
        official.close()
