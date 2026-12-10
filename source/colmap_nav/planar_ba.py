"""
Helpers of the planar bundle adjustments of the global COLMAP model (manhattan_mapper.py,
prior_mapper.py): the floor known, level cameras at a known height.

Alignment A (align_to_map: a robust Sim(3) of the model's planar poses to the map agent's, the
plane of the camera centres made the floor) makes world z up, the scale metric and the camera
centres at z = CAMERA_HEIGHT_M on average. The Python cost functions added to pycolmap's ceres
problem are:
  level   per image the x, y world components of the camera's down axis (camera +y; (0, 0, -1)
          when level) over sin(0.5 degrees);
  gauge   the first image of route 0 held in x, y and yaw (GAUGE_WEIGHT);
  yaw     per image sin(4 (yaw - angle)) / 4 / sin(YAW_SIGMA_DEG), the angle its Manhattan angle
          (geometry.manhattan_yaw of the image, as mapping.py takes it);
and align_axes turns the reconstruction about z by the circular mean (period 90 degrees) of model
yaw - Manhattan angle, so that the maze's walls lie along x and y; retriangulate completes and
merges the tracks and retriangulates from the database's matches.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pyceres
import pycolmap
from colmap_nav import config
from colmap_nav.align import fit_plane, parse_name, planar_poses, robust_sim2
from geometry import CAMERA, MANHATTAN_CONFIDENCE, Camera, FloorMask, manhattan_yaw, points, ranges
from mapping import HORIZON_SHIFT_PX

LOOSE_XY_M = 1e3
"""The x, y sigma of the height prior (m): the prior leaves them to the reprojection."""
BEHIND_ERROR = 1e100
"""A point's error above this is COLMAP's sentinel for a point behind a camera."""
POSE_SIZE = 7
"""A pose is one parameter block: the quaternion (x, y, z, w) then the translation."""


def rotation(q: np.ndarray) -> np.ndarray:
    """The matrix of the (x, y, z, w) quaternion, normalised."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class LevelCost(pyceres.CostFunction):
    """The x, y world components of the camera's down axis (the second row of the world-to-camera
    rotation) over sin(``sigma_deg``)."""

    def __init__(self, sigma_deg: float = config.LEVEL_SIGMA_DEG) -> None:
        super().__init__()
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([POSE_SIZE])
        self.scale = 1 / math.sin(math.radians(sigma_deg))

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        x, y, z, w = parameters[0][:4]
        s = self.scale
        residuals[0] = s * 2 * (x * y + z * w)
        residuals[1] = s * (1 - 2 * (x * x + z * z))
        if jacobians is not None and jacobians[0] is not None:
            jac = np.zeros((2, POSE_SIZE))
            jac[0, :4] = s * 2 * np.array([y, x, w, z])
            jac[1, :4] = s * np.array([-4 * x, 0, -4 * z, 0])
            jacobians[0].reshape(-1)[:] = jac.ravel()
        return True


def centre_yaw(pose: np.ndarray) -> tuple[np.ndarray, float]:
    """The camera centre and the heading (yaw of its z axis in the x-y plane) of a pose block."""
    r = rotation(pose[:4])
    return -r.T @ pose[4:], math.atan2(r[2, 1], r[2, 0])


class GaugeCost(pyceres.CostFunction):
    """A pose's centre x, y and yaw held at ``x, y, yaw`` (x, y in m, scaled by ``weight``); with
    ``hold_yaw`` false, x and y only."""

    def __init__(
        self,
        x: float,
        y: float,
        yaw: float,
        weight: float = config.GAUGE_WEIGHT,
        hold_yaw: bool = True,
    ):
        super().__init__()
        self.set_num_residuals(3)
        self.set_parameter_block_sizes([POSE_SIZE])
        self.target, self.weight, self.hold_yaw = np.array([x, y, yaw]), weight, hold_yaw

    def residual(self, pose: np.ndarray) -> np.ndarray:
        c, yaw = centre_yaw(pose)
        dyaw = (yaw - self.target[2] + math.pi) % (2 * math.pi) - math.pi
        dyaw *= self.hold_yaw
        return self.weight * np.array([c[0] - self.target[0], c[1] - self.target[1], dyaw])

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        pose = np.array(parameters[0])
        residuals[:] = self.residual(pose)
        if jacobians is not None and jacobians[0] is not None:
            jac = np.zeros((3, POSE_SIZE))
            for i in range(POSE_SIZE):
                step = np.zeros(POSE_SIZE)
                step[i] = 1e-6
                jac[:, i] = (self.residual(pose + step) - self.residual(pose - step)) / 2e-6
            jacobians[0].reshape(-1)[:] = jac.ravel()
        return True


def wrap90(angle):
    """``angle`` (radians) wrapped to [-45, 45) degrees: the period of a Manhattan angle."""
    return (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4


class YawCost(pyceres.CostFunction):
    """sin(4 (yaw - ``angle``)) / 4 / sin(``sigma_deg``): the yaw off a Manhattan angle, modulo 90
    degrees, in units of ``sigma_deg`` near zero. The Jacobian is numerical (the quaternion)."""

    def __init__(self, angle: float, sigma_deg: float = config.YAW_SIGMA_DEG) -> None:
        super().__init__()
        self.set_num_residuals(1)
        self.set_parameter_block_sizes([POSE_SIZE])
        self.angle = angle
        self.scale = 1 / (4 * math.sin(math.radians(sigma_deg)))

    def residual(self, pose: np.ndarray) -> float:
        return self.scale * math.sin(4 * (centre_yaw(pose)[1] - self.angle))

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        pose = np.array(parameters[0])
        residuals[0] = self.residual(pose)
        if jacobians is not None and jacobians[0] is not None:
            jac = np.zeros(POSE_SIZE)
            for i in range(4):
                step = np.zeros(POSE_SIZE)
                step[i] = 1e-6
                jac[i] = (self.residual(pose + step) - self.residual(pose - step)) / 2e-6
            jacobians[0].reshape(-1)[:] = jac
        return True


def posed(model: pycolmap.Reconstruction) -> list:
    return [im for im in model.images.values() if im.has_pose]


def camera_stats(model: pycolmap.Reconstruction) -> tuple[np.ndarray, np.ndarray]:
    """Per registered image, |centre z - CAMERA_HEIGHT_M| (m) and the tilt (degrees between the
    camera's -y axis and +z)."""
    height, tilt = [], []
    for im in posed(model):
        r = im.cam_from_world().rotation.matrix()
        height.append(abs(im.projection_center()[2] - config.CAMERA_HEIGHT_M))
        tilt.append(math.degrees(math.acos(np.clip(-r[1, 2], -1, 1))))
    return np.array(height), np.array(tilt)


def align_to_map(model: pycolmap.Reconstruction, agent: list[np.ndarray]) -> None:
    """Alignment A in place: a similarity of the whole model so that z is up, the scale metric
    (a robust Sim(3) of the planar poses to the map agent's) and the camera centres' mean at
    CAMERA_HEIGHT_M."""
    images = posed(model)
    centres = np.array([im.projection_center() for im in images])
    rot = [im.cam_from_world().rotation.matrix() for im in images]
    forward, down = np.array([r[2] for r in rot]), np.array([r[1] for r in rot])
    plane = fit_plane(centres, down)
    planar = planar_poses(plane, centres, forward)
    target = np.array([agent[r][f][:2] for r, f in (parse_name(im.name) for im in images)])
    sim = robust_sim2(planar[:, :2], target)
    # x' = scale * M (x - origin) + (t, height): the rows of M are the plane's axes turned by r.
    rows = sim.r @ np.array([plane.e1, plane.e2])
    m = np.vstack([rows, plane.up])
    shift = np.array([*sim.t, config.CAMERA_HEIGHT_M]) - sim.scale * m @ plane.origin
    model.transform(pycolmap.Sim3d(sim.scale, pycolmap.Rotation3d(m), shift))


def manhattan_angles(model: pycolmap.Reconstruction, images: Path) -> dict[int, float]:
    """Per registered image at MANHATTAN_CONFIDENCE, its Manhattan angle (radians, modulo 90
    degrees) as mapping.py takes it: geometry.manhattan_yaw of the wall points of the floor mask
    and the camera with the horizon shifted by HORIZON_SHIFT_PX."""
    camera = Camera({**CAMERA, "cy": CAMERA["cy"] + HORIZON_SHIFT_PX})
    floor = FloorMask.load()
    angles = {}
    for im in posed(model):
        image = cv2.imread(str(images / im.name))
        yaw, confidence = manhattan_yaw(points(ranges(image, camera, floor)))
        if confidence >= MANHATTAN_CONFIDENCE:
            angles[im.image_id] = math.radians(yaw)
    return angles


def model_yaw(im) -> float:
    """The heading of a registered image (counter-clockwise from x)."""
    r = im.cam_from_world().rotation.matrix()
    return math.atan2(r[2, 1], r[2, 0])


def align_axes(model: pycolmap.Reconstruction, angles: dict[int, float]) -> tuple[float, float]:
    """Turns ``model`` about z by minus the circular mean (period 90 degrees) of model yaw less
    Manhattan angle over ``angles``; returns that mean (radians) and the mean's resultant length."""
    d = np.array([model_yaw(model.images[i]) - a for i, a in angles.items()])
    mean = np.exp(4j * d).mean()
    theta = np.angle(mean) / 4
    c, s = math.cos(-theta), math.sin(-theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    model.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(rot), np.zeros(3)))
    return theta, float(abs(mean))


def retriangulate(model: pycolmap.Reconstruction, cache: pycolmap.DatabaseCache) -> None:
    """Drops the observations over FILTER_PX, then completes and merges tracks and
    retriangulates from the database's matches."""
    mapper = pycolmap.IncrementalMapper(cache)
    mapper.begin_reconstruction(model)
    mapper.observation_manager.filter_all_points3D(config.FILTER_PX, 0.0)
    triangulation = pycolmap.IncrementalTriangulatorOptions()
    mapper.complete_and_merge_tracks(triangulation)
    mapper.retriangulate(triangulation)
    mapper.end_reconstruction(False)
