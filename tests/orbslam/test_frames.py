"""Planar poses from world-to-camera matrices: the round trip and the choice of map frame."""

import math

import numpy as np
from orbslam_nav.frames import Spawn


def tcw_of(x: float, y: float, yaw: float) -> np.ndarray:
    """The world-to-camera pose of a camera at planar pose (x, y, yaw) of the spawn frame of an
    identity first keyframe (camera frame: x right, y down, z ahead)."""
    c, s = math.cos(-yaw), math.sin(-yaw)
    twc = np.eye(4)
    twc[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    twc[:3, 3] = [-y, 0.0, x]
    return np.linalg.inv(twc)


def rigid(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    g = np.eye(4)
    g[:3, :3] = q * np.sign(np.linalg.det(q))
    g[:3, 3] = [1.0, -2.0, 0.5]
    return g


POSES = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (1.5, -0.5, 2.0), (-1.0, 1.0, -3.0)]


def test_round_trip() -> None:
    spawn = Spawn(np.eye(4))
    for pose in POSES:
        assert np.allclose(spawn.pose(tcw_of(*pose)), pose)


def test_left_of_the_heading_is_positive_y_and_yaw() -> None:
    x, y, yaw = Spawn(np.eye(4)).pose(tcw_of(0.0, 1.0, math.pi / 2))
    assert np.allclose((x, y, yaw), (0.0, 1.0, math.pi / 2))


def test_any_map_frame_gives_the_same_poses() -> None:
    """The map frame of a merged atlas is arbitrary: only the first keyframe fixes the origin."""
    g = rigid(1)
    first = tcw_of(0.3, -0.2, 0.7)
    spawn, moved = Spawn(first), Spawn(first @ np.linalg.inv(g))
    assert np.allclose(spawn.pose(first), (0.0, 0.0, 0.0), atol=1e-9)
    for pose in POSES:
        tcw = tcw_of(*pose)
        assert np.allclose(spawn.pose(tcw), moved.pose(tcw @ np.linalg.inv(g)))
