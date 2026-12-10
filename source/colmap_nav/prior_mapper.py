"""
Bundle adjustment of the database's matches triangulated from the map agent's poses, with priors.

    uv run source/colmap_nav/prior_mapper.py --data data/eval/dev_like/10-c1

Every stride image of <data>/colmap/<--database> (default database.db) gets the map agent's frozen
pose (level camera at config.POSE_HEIGHT_M, yaw from the pose; the model is in the map agent's
frame, no alignment) and the fixed intrinsics. The matches are triangulated with those poses fixed
(tracks completed and merged, observations over FILTER_PX dropped). Then ROUNDS rounds of: bundle
adjustment (Huber 1 px) with, per image, x, y towards the map agent's pose over XY_SIGMA_M, yaw
towards its yaw over YAW_SIGMA_DEG, the height prior and the level residuals of planar_ba, and the
point-height bound of
manhattan_mapper --point-bound; then retriangulation and the filter. Prints per round the cost,
points, reprojection and the poses' distance (m) and yaw difference (deg) from the map agent's.
Writes <data>/colmap/sparse/mapagent_prior/0.
"""

from __future__ import annotations

import argparse
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pyceres
import pycolmap
from colmap_nav import config
from colmap_nav.align import cam_from_world, parse_name
from colmap_nav.manhattan_mapper import add_point_bound, adjuster
from colmap_nav.planar_ba import (
    BEHIND_ERROR,
    POSE_SIZE,
    LevelCost,
    centre_yaw,
    posed,
    retriangulate,
)
from frozen_map import MAP_NAME
from pycolmap import cost_functions

ROUNDS = 2
XY_SIGMA_M = 0.03
YAW_SIGMA_DEG = 2.0
OUT = "mapagent_prior"


class YawPriorCost(pyceres.CostFunction):
    """The pose's yaw less ``yaw`` (wrapped), over ``YAW_SIGMA_DEG``. The Jacobian is numerical
    (the quaternion)."""

    def __init__(self, yaw: float) -> None:
        super().__init__()
        self.set_num_residuals(1)
        self.set_parameter_block_sizes([POSE_SIZE])
        self.yaw, self.scale = yaw, 1 / math.radians(YAW_SIGMA_DEG)

    def residual(self, pose: np.ndarray) -> float:
        d = centre_yaw(pose)[1] - self.yaw
        return self.scale * math.atan2(math.sin(d), math.cos(d))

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


def adjust(model: pycolmap.Reconstruction, agent: dict[int, np.ndarray]) -> float:
    """One bundle adjustment of ``model`` (``agent``: image id -> the map agent's x, y, yaw) with
    the priors of the module doc; its final cost."""
    ba = adjuster(model, False)
    covariance = np.diag([XY_SIGMA_M**2, XY_SIGMA_M**2, config.HEIGHT_SIGMA_M**2])
    kept = []  # the cost functions live as long as the problem
    for im in posed(model):
        x, y, yaw = agent[im.image_id]
        pose = im.frame.rig_from_world.params
        costs = [
            cost_functions.AbsolutePosePositionPriorCost(
                covariance, [x, y, config.CAMERA_HEIGHT_M]
            ),
            LevelCost(),
            YawPriorCost(yaw),
        ]
        for cost in costs:
            ba.problem.add_residual_block(cost, None, [pose])
        kept += costs
    add_point_bound(ba.problem, model, kept)
    return ba.solve().ceres_summary.final_cost


def report(
    label: str,
    model: pycolmap.Reconstruction,
    agent: dict[int, np.ndarray],
    cost: float | None,
    t0: float,
) -> None:
    model.update_point_3d_errors()
    errors = np.array([p.error for p in model.points3D.values()])
    errors = errors[errors <= BEHIND_ERROR]
    metres, degrees = [], []
    for im in posed(model):
        centre, yaw = centre_yaw(np.array(im.frame.rig_from_world.params))
        x, y, target = agent[im.image_id]
        metres.append(math.hypot(centre[0] - x, centre[1] - y))
        d = yaw - target
        degrees.append(abs(math.degrees(math.atan2(math.sin(d), math.cos(d)))))

    def spread(values: list[float], unit: str) -> str:
        p50, p90 = np.percentile(values, [50, 90])
        return f"p50 {p50:.3f} p90 {p90:.3f} max {max(values):.3f} {unit}"

    cost_text = "-" if cost is None else f"{cost:.4g}"
    print(
        f"{label:>10s}  cost {cost_text:>10s}  points {model.num_points3D():6d}  "
        f"reproj {errors.mean():.3f} px  |pose - map agent| {spread(metres, 'm')}, "
        f"{spread(degrees, 'deg')}  ({time.perf_counter() - t0:.0f} s)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--database", default=None, help="in <data>/colmap")
    args = p.parse_args()
    root = args.data / "colmap"
    database = args.database or "database.db"
    t0 = time.perf_counter()

    with np.load(args.data / MAP_NAME) as saved:
        poses = [saved[f"poses_{r}"] for r in range(len([k for k in saved.files if "poses_" in k]))]
    model = pycolmap.Reconstruction()
    agent = {}
    with pycolmap.Database.open(root / database) as db:
        for camera in db.read_all_cameras():
            model.add_camera_with_trivial_rig(camera)
        for im in db.read_all_images():
            route, frame = parse_name(im.name)
            agent[im.image_id] = poses[route][frame]
            r, t = cam_from_world(*agent[im.image_id], config.POSE_HEIGHT_M)
            image = pycolmap.Image(
                im.name,
                db.read_keypoints(im.image_id)[:, :2].astype(float),
                im.camera_id,
                im.image_id,
            )
            model.add_image_with_trivial_frame(image, pycolmap.Rigid3d(pycolmap.Rotation3d(r), t))

        options = pycolmap.IncrementalPipelineOptions()
        options.ba_refine_focal_length = False
        options.ba_refine_principal_point = False
        options.ba_refine_extra_params = False
        options.ba_use_gpu = False
        with tempfile.TemporaryDirectory() as scratch:
            model = pycolmap.triangulate_points(
                model,
                root / database,
                root / "images",
                scratch,
                options=options,
                refine_intrinsics=False,
            )
        cache = pycolmap.DatabaseCache.create(db, pycolmap.DatabaseCacheOptions())
        retriangulate(model, cache)
        pycolmap.ObservationManager(model).filter_all_points3D(config.FILTER_PX, 0.0)
        print(f"{database}: {model.num_reg_images()} images", flush=True)
        report("fixed", model, agent, None, t0)
        for n in range(1, ROUNDS + 1):
            cost = adjust(model, agent)
            retriangulate(model, cache)
            pycolmap.ObservationManager(model).filter_all_points3D(config.FILTER_PX, 0.0)
            report(f"round {n}", model, agent, cost, t0)

    out = root / "sparse" / OUT
    shutil.rmtree(out, ignore_errors=True)
    (out / "0").mkdir(parents=True)
    model.write(out / "0")
    print(f"{out / '0'}: {model.num_reg_images()} images, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
