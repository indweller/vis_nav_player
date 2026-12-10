"""
A depth image from one frame, for ORB-SLAM3's RGB-D mode: the images are all there is, so the
depth is read off them. Wall columns get ``geometry.ranges``' floor-plane range (a vertical
wall's z-depth is the same on every row of a column), floor pixels the floor plane's.
"""

from __future__ import annotations

import functools

import numpy as np
from geometry import CAMERA, CAMERA_HEIGHT, Camera, FloorMask, ranges

HORIZON_SHIFT_PX = 1.0
"""Added to cy for the ranges (the shift mapping.py gives geometry.ranges)."""


@functools.cache
def floor_mask() -> FloorMask:
    return FloorMask.load()


def depth_image(image: np.ndarray, height: float = CAMERA_HEIGHT, floor=None) -> np.ndarray:
    """The z-depth (float32, metres, 0 where unknown) of a BGR ``image`` taken by a camera
    ``height`` metres above the floor (``geometry.CAMERA_HEIGHT`` for the frames,
    ``goal.TARGET_CAMERA_HEIGHT`` for the goal photos). ``floor`` maps an image to its boolean
    floor mask (default: geometry's FloorMask)."""
    floor = floor or floor_mask()
    shifted = Camera({**CAMERA, "cy": CAMERA["cy"] + HORIZON_SHIFT_PX}, height)
    bearing, rng = ranges(image, shifted, floor)
    v = (np.arange(image.shape[0]) + 0.5)[:, None]
    mask = floor(image)
    sky = (image >= 250).all(axis=2)
    z_wall = (rng * np.cos(np.radians(bearing)))[None, :]
    with np.errstate(invalid="ignore"):
        foot = np.where(np.isfinite(rng), shifted.floor_rows(np.nan_to_num(rng, nan=1.0)), 0)
    wall = (v < foot[None, :]) & ~mask & ~sky & np.isfinite(z_wall)
    below = v - CAMERA["cy"]
    with np.errstate(divide="ignore"):
        z_floor = np.where(below > 0, height * CAMERA["fy"] / below, 0)
    depth = np.where(wall, z_wall, np.where(mask & (below > 0), z_floor, 0.0))
    return depth.astype(np.float32)
