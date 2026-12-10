"""Open both viewers briefly on recorded data; never creates an SDK session."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from display import RestartableDisplay
from isolated_viewer import IsolatedViewer
from vis_nav_sdk.session import Observation
from vis_nav_sdk.telemetry import Telemetry


def main():
    # Ensure this is a native video test, not the SDL dummy driver.
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        raise SystemExit("Unset SDL_VIDEODRIVER before the native viewer check")
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frame", type=Path, default=root / "docs/fixtures/actual_camera_000400.png"
    )
    parser.add_argument(
        "--composite", type=Path, default=root / "docs/figures/05_actual_camera_dashboard.png"
    )
    args = parser.parse_args()
    frame = cv2.imread(str(args.frame))
    composite = cv2.imread(str(args.composite))
    if frame is None or composite is None:
        raise RuntimeError("Recorded input unavailable")
    h, w = frame.shape[:2]
    info = NS(
        camera=NS(width=w, height=h),
        challenge={"name": "OFFLINE RECORDED VIEW"},
        limits=NS(attempts_allowed=None, attempts_used=0, max_steps=10),
        session_id="offline-recording",
        targets=[np.zeros_like(frame)] * 4,
    )
    local, official = RestartableDisplay(), IsolatedViewer()
    try:
        assert local.restart()
        deadline = time.monotonic() + 10
        while not local.poll().fresh and time.monotonic() < deadline:
            time.sleep(0.02)
        if not local.poll().fresh:
            raise RuntimeError("Native local Pygame window did not start")
        official.open()
        official.attach(info)
        official.update(
            Observation(frame, 0, 10), Telemetry(), NS(hud=lambda: ["offline recording"])
        )
        local.offer(composite)
        if not official.rendered.wait(8):
            raise RuntimeError("Native official viewer did not render")
        time.sleep(0.5)
        if not local.poll().fresh:
            raise RuntimeError("Native local Pygame window stopped responding")
        print(
            "PASS: both native viewer processes initialized; official viewer rendered a "
            "recorded frame; no SDK session."
        )
    finally:
        if local._bridge is not None:
            local._bridge.close()
        local.close()
        official.close()
        if official.process is not None:
            try:
                official.process.wait(timeout=5)
            except Exception:
                official.process.kill()
                official.process.wait(timeout=5)


if __name__ == "__main__":
    main()
