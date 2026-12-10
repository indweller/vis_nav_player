"""colmap_nav.align on synthetic data: no COLMAP run."""

from __future__ import annotations

import math

import numpy as np
from colmap_nav.align import (
    WORLD_PLANE,
    cam_from_world,
    fit_plane,
    image_name,
    parse_name,
    planar_poses,
    robust_sim2,
    tilt_degrees,
)


def rot2(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_robust_sim2_recovers_transform_with_outliers() -> None:
    rng = np.random.default_rng(0)
    src = rng.uniform(-5, 5, (500, 2))
    scale, angle, t = 2.5, 0.7, np.array([3.0, -1.0])
    dst = scale * src @ rot2(angle).T + t + rng.normal(0, 0.01, src.shape)
    bad = rng.choice(500, 50, replace=False)
    dst[bad] += rng.uniform(-20, 20, (50, 2))
    sim = robust_sim2(src, dst)
    assert abs(sim.scale - scale) < 0.01
    assert np.abs(sim.r - rot2(angle)).max() < 0.01
    assert np.abs(sim.t - t).max() < 0.05
    assert not sim.inliers[bad].any()
    assert sim.inliers.sum() > 350


def test_planar_poses_of_level_cameras_on_a_tilted_plane() -> None:
    rng = np.random.default_rng(1)
    # A model frame whose floor is tilted: a rotation taking the true (x, y, up) to the model.
    axis = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    tilt = np.eye(3) + math.sin(0.4) * k + (1 - math.cos(0.4)) * k @ k
    xy = rng.uniform(-3, 3, (200, 2))
    yaw = rng.uniform(-math.pi, math.pi, 200)
    # Floor frame (x ahead, y left, z up); the camera looks along its x with -z as its y (down).
    centres = (tilt @ np.column_stack([xy, np.zeros(200)]).T).T
    forward = (tilt @ np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros(200)]).T).T
    down = np.tile(tilt @ np.array([0.0, 0.0, -1.0]), (200, 1))
    plane = fit_plane(centres, down)
    assert np.allclose(plane.up, tilt @ [0, 0, 1])
    assert tilt_degrees(plane, down).max() < 1e-6
    planar = planar_poses(plane, centres, forward)
    # Equal to the truth up to a rotation and a shift of the plane's basis.
    sim = robust_sim2(planar[:, :2], xy)
    assert abs(sim.scale - 1) < 1e-6
    out = sim.poses(planar)
    assert np.abs(out[:, :2] - xy).max() < 1e-6
    assert np.abs((out[:, 2] - yaw + math.pi) % (2 * math.pi) - math.pi).max() < 1e-6


def test_image_names_round_trip_and_sort_by_route_then_frame() -> None:
    pairs = [(r, f) for r in (0, 1, 2, 9) for f in (0, 3, 99, 1000, 15603)]
    assert [parse_name(image_name(r, f)) for r, f in pairs] == pairs
    assert sorted(image_name(r, f) for r, f in pairs[::-1]) == [image_name(r, f) for r, f in pairs]


def test_rigid_fit_has_unit_scale_and_inverts() -> None:
    rng = np.random.default_rng(2)
    src = rng.uniform(-5, 5, (300, 2))
    dst = 1.3 * src @ rot2(-0.4).T + [1.0, 2.0]  # a scaled copy: a rigid fit cannot absorb it
    assert robust_sim2(src, dst, with_scale=False).scale == 1.0
    dst = src @ rot2(-0.4).T + [1.0, 2.0]
    sim = robust_sim2(src, dst, with_scale=False)
    poses = np.column_stack([src, rng.uniform(-3, 3, 300)])
    assert np.abs(sim.inverse_poses(sim.poses(poses)) - poses).max() < 1e-9


def test_planar_pose_round_trips_through_cam_from_world() -> None:
    for yaw in (0.0, 0.5, math.pi / 2, 3.0, -2.0, -math.pi / 2):
        r, t = cam_from_world(1.5, -0.7, yaw, 0.2)
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)
        centre = -r.T @ t
        assert np.allclose(centre, [1.5, -0.7, 0.2])
        # Camera axes: y down, z ahead, x to the right of the heading.
        assert np.allclose(r.T @ [0, 1, 0], [0, 0, -1])
        assert np.allclose(r.T @ [0, 0, 1], [math.cos(yaw), math.sin(yaw), 0])
        assert np.allclose(r.T @ [1, 0, 0], [math.sin(yaw), -math.cos(yaw), 0])
        x, y, back = planar_poses(WORLD_PLANE, centre[None], r[2][None])[0]
        assert np.allclose([x, y], [1.5, -0.7])
        assert abs((back - yaw + math.pi) % (2 * math.pi) - math.pi) < 1e-12
