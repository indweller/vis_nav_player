"""
Map-frame camera poses as planar poses in the spawn frame: route 0's first keyframe is the
origin, x ahead and y to the left of its heading (yaw counter-clockwise from x, as geometry's
poses). ORB-SLAM3's world frame is a camera frame (x right, y down, z ahead) and the camera is
level, so the floor is the frame's x-z plane and the heading is the camera's z axis on it.
"""

from __future__ import annotations

import math

import numpy as np


def planar(rotation: np.ndarray, position: np.ndarray) -> tuple[float, float, float]:
    """``(x, y, yaw)`` of a camera at ``position`` looking along ``rotation``'s z axis, both in
    a frame whose x-z plane is the floor."""
    ahead = rotation @ np.array([0.0, 0.0, 1.0])
    return float(position[2]), float(-position[0]), math.atan2(-ahead[0], ahead[2])


class Spawn:
    """The planar frame of the keyframe whose world-to-camera pose is ``tcw0``."""

    def __init__(self, tcw0: np.ndarray) -> None:
        self.tcw0 = np.asarray(tcw0, float)

    def pose(self, tcw: np.ndarray) -> tuple[float, float, float]:
        """The planar pose of a camera whose world-to-camera pose is ``tcw`` (map frame)."""
        twc = np.linalg.inv(tcw)
        relative = self.tcw0 @ twc  # the camera in the spawn camera's frame
        return planar(relative[:3, :3], relative[:3, 3])

    def poses(self, tcw: np.ndarray) -> np.ndarray:
        """``(n, 3)`` planar poses of ``(n, 4, 4)`` world-to-camera poses."""
        return np.array([self.pose(t) for t in tcw]).reshape(-1, 3)


def origin(kf_time: np.ndarray, kf_tcw: np.ndarray) -> np.ndarray:
    """The world-to-camera pose of route 0's first keyframe (the earliest timestamp)."""
    return kf_tcw[int(np.argmin(kf_time))]
