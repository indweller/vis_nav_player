"""
The ORB-SLAM3 RGB-D settings file and the System it opens. Frames are fed one at a time, each
only once local mapping is idle, so a run does not depend on how fast the machine is.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from geometry import CAMERA

VOCAB = Path(__file__).resolve().parent / "vocab" / "ORBvoc.txt"
DT = 1 / 30
"""Seconds between frames: one increasing clock over all routes."""
BASELINE_M = 0.1
"""Camera.bf = BASELINE_M * fx: RGB-D's virtual stereo baseline."""
TH_DEPTH = 40.0
"""ThDepth, in baselines: points nearer than 4 m are close."""
IDLE_TIMEOUT = 5.0
"""Seconds to wait for an idle local mapper before feeding the frame anyway."""
SERIAL_TIMEOUT = 600.0
"""Seconds to wait for a quiet system (``wait_serial``) before feeding the frame anyway."""
SHUTDOWN_TIMEOUT = 60.0

BUILD_FLAGS = {"Tracking.RelocaliseAllMaps": 0}
"""Mapping the routes: upstream relocalisation."""
LOCALISE_FLAGS = {
    "System.KeepLoadedMapActive": 1,
    "Tracking.RelocaliseAllMaps": 1,
    "Tracking.LocalisationAlwaysRelocalise": 1,
}
"""Localising on a loaded atlas (patched ORB-SLAM3)."""

TEMPLATE = """%YAML:1.0
Camera.type: "PinHole"
Camera.fx: {fx}
Camera.fy: {fy}
Camera.cx: {cx}
Camera.cy: {cy}
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.width: {width}
Camera.height: {height}
Camera.bf: {bf}
Camera.fps: 30
Camera.RGB: 0
ThDepth: {th_depth}
DepthMapFactor: 1.0
ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 5
ORBextractor.iniThFAST: 12
ORBextractor.minThFAST: 4
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""


def write(path: Path, flags: dict, save_to: Path | None = None) -> Path:
    """The RGB-D yaml at ``path``: the camera of geometry.CAMERA, then ``flags``. The atlas is
    written by shutdown() to ``save_to`` (".osa" is added), or not at all."""
    text = TEMPLATE.format(
        bf=BASELINE_M * CAMERA["fx"],
        th_depth=TH_DEPTH,  # a float: ORB-SLAM3 reads it as one
        **CAMERA,
    )
    if save_to:
        text += f'System.SaveAtlasToFile: "{Path(save_to).resolve()}"\n'
    text += "".join(f"{key}: {value}\n" for key, value in flags.items())
    path.write_text(text)
    return path


def open_system(flags: dict, load_atlas: Path | None = None, save_to: Path | None = None):
    """An RGB-D orbslam3_py.System with ``flags``, the atlas of ``load_atlas`` (".osa" added)
    loaded if given."""
    import orbslam3_py

    with tempfile.TemporaryDirectory() as tmp:
        settings = write(Path(tmp) / "rgbd.yaml", flags, save_to)
        return orbslam3_py.System(
            str(VOCAB),
            str(settings),
            str(Path(load_atlas).resolve()) if load_atlas else "",
            orbslam3_py.Sensor.RGBD,
        )


def wait_idle(slam) -> bool:
    """Blocks until local mapping is idle; False when IDLE_TIMEOUT passed first."""
    deadline = time.perf_counter() + IDLE_TIMEOUT
    while not slam.is_local_mapping_idle():
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.001)
    return True


def wait_serial(slam) -> bool:
    """Blocks until local mapping is idle, loop closing has no pending keyframes (and is not
    correcting a loop or a merge) and no global BA is running; False when SERIAL_TIMEOUT passed
    first."""
    deadline = time.perf_counter() + SERIAL_TIMEOUT
    while not (
        slam.is_local_mapping_idle() and slam.is_loop_closing_idle() and not slam.is_running_gba()
    ):
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.001)
    return True


def shutdown(slam) -> None:
    """slam.shutdown() (which writes the atlas if asked to); the process exits if it hangs."""
    done = threading.Event()

    def run():
        slam.shutdown()
        done.set()

    threading.Thread(target=run, daemon=True).start()
    if not done.wait(SHUTDOWN_TIMEOUT):
        print(f"shutdown() hung for {SHUTDOWN_TIMEOUT:.0f} s", flush=True)
        os._exit(1)


@contextmanager
def captured_log(path: Path):
    """The C++ side prints to fd 1: send it to ``path`` for the duration."""
    sys.stdout.flush()
    saved = os.dup(1)
    with open(path, "w") as f:
        os.dup2(f.fileno(), 1)
        try:
            yield
        finally:
            os.dup2(saved, 1)
            os.close(saved)
