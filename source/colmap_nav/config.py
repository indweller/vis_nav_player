"""Settings of the offline COLMAP reconstruction of a recording (build_model.py)."""

from __future__ import annotations

import json
from pathlib import Path

# The simulator's camera, one shared PINHOLE camera with fixed intrinsics.
WIDTH, HEIGHT = 320, 240
FX = FY = 92.0
CX, CY = 160.0, 120.0
CAMERA_PARAMS = f"{FX},{FY},{CX},{CY}"

# SIFT on the CPU; the peak threshold is half of COLMAP's default (0.02 / 3 octave levels).
MAX_FEATURES = 4096
PEAK_THRESHOLD = 0.02 / 3 / 2

# Every STRIDE-th frame is used: 3 when a FORWARD step is shorter than FINE_STEP_M, else 1.
FINE_STEP_M = 0.05

SEQUENTIAL_OVERLAP = 10  # images after the stride
SPATIAL_NEIGHBOURS = 20
SPATIAL_DISTANCE_M = 1.0  # between the map agent's poses

INCREMENTAL_LIMIT_S = 60 * 60


def frame_stride(data: Path) -> int:
    """The frame stride of the recording at ``data``, from its motion.json FORWARD step."""
    dx = json.loads((data / "motion.json").read_text())["FORWARD"]["dx"]
    return 3 if dx < FINE_STEP_M else 1


# prior_mapper.py: the map agent's poses as COLMAP poses.
POSE_HEIGHT_M = 0.20

# planar_ba.py, manhattan_mapper.py: the camera is level, at a known height, in a z-up metric world.
CAMERA_HEIGHT_M = 0.20
HEIGHT_SIGMA_M = 0.005
LEVEL_SIGMA_DEG = 0.5
GAUGE_WEIGHT = 1e4
"""Residual scale of the first image's x, y (m) and yaw (rad) prior: effectively fixed."""
FILTER_PX = 4.0
BA_ROUNDS = 3
BA_MAX_ITERATIONS = 300

# manhattan_mapper.py yaw: the Manhattan angle of an image (geometry.manhattan_yaw) against the
# model's yaw.
YAW_SIGMA_DEG = 1.0
"""The yaw residual's scale: sin(4 d) / 4 / sin(sigma) for a yaw d off the angle (modulo 90)."""
YAW_GATE_DEG = 30.0
"""An image takes part in a round when its yaw is within this of its Manhattan angle (modulo 90)."""

# Wall points: where the model's 3D points on a wall are (colmap_map.py, manhattan_mapper.py).
WALL_HEIGHT_M = 0.30
"""A wall's height (scripts/orb_step0.R_WALL_HEIGHT, fitted on renders: vis_nav_sim does not
expose it)."""
WALL_Z_M = (0.02, WALL_HEIGHT_M)
"""Points with z in this range are wall points: above the floor, up to the wall's top."""
