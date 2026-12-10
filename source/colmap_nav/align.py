"""
Camera poses of a COLMAP model as planar poses, and their robust Sim(3) alignment to 2D targets.

COLMAP's frame is a camera frame (x right, y down, z ahead) up to an unknown rotation and scale,
and the simulator's camera is level on a flat floor: the floor is the plane of the camera centres,
up is the plane's normal on the side opposite the cameras' mean +y, and the heading is the camera's
z axis projected on the plane. The plane's 2D basis (e1, e2, up) is right-handed, so a planar pose
is a pose of the map frame (x ahead, y left, yaw counter-clockwise from x) up to a Sim(2).
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple

import numpy as np

NAME = re.compile(r"r(\d+)_(\d+)\.jpg")


def image_name(route: int, frame: int) -> str:
    """The image name of ``traj_<route>/<frame>.jpg``; names sort by route, then frame."""
    return f"r{route}_{frame:06d}.jpg"


def parse_name(name: str) -> tuple[int, int]:
    """``(route, frame)`` of an image name."""
    m = NAME.fullmatch(name)
    if m is None:
        raise ValueError(f"not an image name: {name!r}")
    return int(m[1]), int(m[2])


class Plane(NamedTuple):
    origin: np.ndarray  # (3,) the centres' mean
    e1: np.ndarray  # (3,) in-plane axes, e1 x e2 = up
    e2: np.ndarray
    up: np.ndarray


def fit_plane(centres: np.ndarray, down: np.ndarray) -> Plane:
    """The SVD plane of ``(n, 3)`` camera centres, up away from the mean of the ``(n, 3)``
    camera +y axes ``down`` (COLMAP's y is down)."""
    origin = centres.mean(0)
    _, _, vt = np.linalg.svd(centres - origin)
    normal = vt[2]
    up = -normal if normal @ down.mean(0) > 0 else normal
    e1 = vt[0] - (vt[0] @ up) * up
    e1 /= np.linalg.norm(e1)
    return Plane(origin, e1, np.cross(up, e1), up)


def tilt_degrees(plane: Plane, down: np.ndarray) -> np.ndarray:
    """Per camera, the angle between its -y axis and the plane's up."""
    return np.degrees(np.arccos(np.clip(-down @ plane.up, -1.0, 1.0)))


def planar_poses(plane: Plane, centres: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """``(n, 3)`` ``(x, y, yaw)``: the centres projected to the plane, the yaw of the cameras'
    ``(n, 3)`` z axes projected on it, in the plane's basis."""
    d = centres - plane.origin
    x, y = d @ plane.e1, d @ plane.e2
    yaw = np.arctan2(forward @ plane.e2, forward @ plane.e1)
    return np.column_stack([x, y, yaw])


def heights(plane: Plane, points: np.ndarray) -> np.ndarray:
    """Heights of 3D ``points`` above the plane."""
    return (points - plane.origin) @ plane.up


def plane_coordinates(plane: Plane, points: np.ndarray) -> np.ndarray:
    """``(n, 2)`` in-plane coordinates of 3D ``points``."""
    d = points - plane.origin
    return np.column_stack([d @ plane.e1, d @ plane.e2])


class Sim2(NamedTuple):
    scale: float
    r: np.ndarray  # (2, 2) rotation
    t: np.ndarray  # (2,)
    inliers: np.ndarray  # (n,) bool, the points of the last fit

    def points(self, xy: np.ndarray) -> np.ndarray:
        return self.scale * xy @ self.r.T + self.t

    def inverse_points(self, xy: np.ndarray) -> np.ndarray:
        return (xy - self.t) @ self.r / self.scale

    def poses(self, poses: np.ndarray) -> np.ndarray:
        """``(n, 3)`` planar poses moved by the transform, yaw included."""
        yaw = poses[:, 2] + math.atan2(self.r[1, 0], self.r[0, 0])
        return np.column_stack(
            [self.points(poses[:, :2]), (yaw + math.pi) % (2 * math.pi) - math.pi]
        )

    def inverse_poses(self, poses: np.ndarray) -> np.ndarray:
        """``(n, 3)`` planar poses taken back through the transform."""
        yaw = poses[:, 2] - math.atan2(self.r[1, 0], self.r[0, 0])
        return np.column_stack(
            [self.inverse_points(poses[:, :2]), (yaw + math.pi) % (2 * math.pi) - math.pi]
        )


def umeyama(
    src: np.ndarray, dst: np.ndarray, with_scale: bool = True
) -> tuple[float, np.ndarray, np.ndarray]:
    """Scale, rotation and translation with ``dst ~ scale * src @ r.T + t`` (no reflection; the
    scale is 1 without ``with_scale``)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    flip = np.diag([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    r = u @ flip @ vt
    scale = float((s * np.diag(flip)).sum() / (a**2).sum(1).mean()) if with_scale else 1.0
    return scale, r, md - scale * r @ ms


MAD_SIGMA = 1.4826
"""A Gaussian's sigma is MAD_SIGMA times its MAD."""


def robust_sim2(
    src: np.ndarray, dst: np.ndarray, rounds: int = 3, k: float = 3.0, with_scale: bool = True
) -> Sim2:
    """Umeyama on all points, then ``rounds`` times: drop the points whose residual is over ``k``
    times the scaled MAD (1.4826 x the median absolute deviation) of the residuals and refit on
    the rest. A rigid fit without ``with_scale``."""
    scale, r, t = umeyama(src, dst, with_scale)
    inliers = np.ones(len(src), bool)
    for _ in range(rounds):
        residual = np.linalg.norm(scale * src @ r.T + t - dst, axis=1)
        mad = np.median(np.abs(residual - np.median(residual)))
        inliers = residual <= max(k * MAD_SIGMA * mad, 1e-9)
        if inliers.sum() < 3:
            break
        scale, r, t = umeyama(src[inliers], dst[inliers], with_scale)
    return Sim2(scale, r, t, inliers)


def cam_from_world(x: float, y: float, yaw: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)``, ``p_cam = R @ p_world + t``, of a level camera at ``(x, y, height)`` looking
    along ``yaw`` (counter-clockwise from x), in a world with z up. The camera's x is to the
    right, y down and z ahead."""
    c, s = math.cos(yaw), math.sin(yaw)
    ahead, right, down = [c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]
    r = np.array([right, down, ahead])
    return r, -r @ np.array([x, y, height])


WORLD_PLANE = Plane(
    np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
)
"""The floor of a z-up world: ``planar_poses`` of centres and z axes in it give ``(x, y, yaw)``."""


def camera_arrays(images) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Names, centres, z axes (ahead) and y axes (down), in the model frame, of registered
    pycolmap images."""
    names, centres, forward, down = [], [], [], []
    for im in images:
        rot = im.cam_from_world().rotation.matrix()
        names.append(im.name)
        centres.append(im.projection_center())
        forward.append(rot[2])
        down.append(rot[1])
    return names, np.array(centres), np.array(forward), np.array(down)
