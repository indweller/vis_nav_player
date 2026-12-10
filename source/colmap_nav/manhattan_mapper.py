"""
The global model with every camera's rotation taken from the Manhattan angles, then released.

    uv run source/colmap_nav/manhattan_mapper.py --data data/eval/dev_like/10-c1

pycolmap's global mapper cannot take rotations from an input reconstruction (it builds its own from
the database and runs its rotation averaging), so this is path B. Takes
<data>/colmap/sparse/<--input>/0 (default global), aligned as planar_ba does (alignment A, then
the axes turned by planar_ba.align_axes, world z up).
Rotations:
  level   every camera keeps its yaw, with zero roll and pitch;
  yaw     per confident image the correction c = wrap90(Manhattan angle - model yaw), kept when
          |c| < YAW_GATE_DEG; the other images take c interpolated linearly over the frame index
          between the nearest kept images of their route, constant beyond the route's ends.
          yaw += c.
Then BA_ROUNDS rounds of: bundle adjustment with the rotation blocks constant (positions and points
free, Huber 1 px), observations over FILTER_PX dropped, tracks completed and merged,
retriangulation. Then FREE_ROUNDS rounds with the rotations free, under the level residuals, a yaw
residual per image towards its corrected yaw (sin(4 d) / 4 / sin(YAW_SIGMA_DEG), no robust loss),
and the height prior; gauge: the earlier of the two route 0 images farthest apart held in x, y and
yaw, and their distance held at its value before these rounds.
The first of those rounds ends with the retriangulation, the last with the filter. Writes
<data>/colmap/sparse/global_manhattan/0.
  --yaw-prior confident (default)  the free rounds' yaw residual only on the kept images; all: on
          every image, the interpolated ones towards their interpolated yaw.
  --point-bound  in every BA round, per 3D point of a subset of POINT_BOUND_SUBSET (spatially
          uniform over x, y, refreshed before each BA), max(0, -z) / 0.01 +
          max(0, z - WALL_HEIGHT_M) / 0.01, Huber 1; writes global_manhattan_bound/0.
  --action-priors  in every BA round, from <data>/traj_<r>/data_info.json the actions of the ticks
          between consecutive registered images of a route (image a's frame f to b's frame g: ticks
          f .. g-1): turn-only (LEFT, RIGHT, IDLE) pairs, centre_b - centre_a in x, y over 0.01 m;
          all FORWARD or all BACKWARD pairs of n ticks, in image a's yaw frame (d_along - sign * n *
          motion.json FORWARD dx) / (0.015 sqrt(n)) and d_cross / 0.01 m, Huber 1; mixed pairs none.
          Plus the first registered image of each route, pairwise x, y over 0.05 m. Writes
          global_manhattan[_bound]_actions/0.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pyceres
import pycolmap
from colmap_nav import config
from colmap_nav.align import parse_name
from colmap_nav.planar_ba import (
    BEHIND_ERROR,
    LOOSE_XY_M,
    POSE_SIZE,
    GaugeCost,
    LevelCost,
    YawCost,
    align_axes,
    align_to_map,
    camera_stats,
    centre_yaw,
    manhattan_angles,
    model_yaw,
    posed,
    retriangulate,
    wrap90,
)
from frozen_map import MAP_NAME
from pycolmap import cost_functions

DEFAULT = "data/eval/dev_like/10-c1"
FREE_ROUNDS = 2
POINT_BOUND_SUBSET = 15000
POINT_BOUND_SIGMA_M = 0.01
POINT_BOUND_CELL_M = 0.1
TURN_SIGMA_M = 0.01
STRAIGHT_ALONG_SIGMA_M = 0.015
STRAIGHT_CROSS_SIGMA_M = 0.01
SPAWN_SIGMA_M = 0.05
TURNS = {"LEFT", "RIGHT", "IDLE"}


class DistanceCost(pyceres.CostFunction):
    """The distance between two camera centres less ``target`` (m), scaled by ``weight``. The
    Jacobian is numerical."""

    def __init__(self, target: float, weight: float = config.GAUGE_WEIGHT) -> None:
        super().__init__()
        self.set_num_residuals(1)
        self.set_parameter_block_sizes([POSE_SIZE, POSE_SIZE])
        self.target, self.weight = target, weight

    def residual(self, a: np.ndarray, b: np.ndarray) -> float:
        return self.weight * (np.linalg.norm(centre_yaw(a)[0] - centre_yaw(b)[0]) - self.target)

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        blocks = [np.array(parameters[0]), np.array(parameters[1])]
        residuals[0] = self.residual(*blocks)
        for k in range(2):
            if jacobians is not None and jacobians[k] is not None:
                jac = np.zeros(POSE_SIZE)
                for i in range(POSE_SIZE):
                    up, down = [b.copy() for b in blocks], [b.copy() for b in blocks]
                    up[k][i] += 1e-6
                    down[k][i] -= 1e-6
                    jac[i] = (self.residual(*up) - self.residual(*down)) / 2e-6
                jacobians[k].reshape(-1)[:] = jac
        return True


class PointBoundCost(pyceres.CostFunction):
    """(max(0, -z) + max(0, z - WALL_HEIGHT_M)) / POINT_BOUND_SIGMA_M of a point's xyz."""

    def __init__(self) -> None:
        super().__init__()
        self.set_num_residuals(1)
        self.set_parameter_block_sizes([3])

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        z = parameters[0][2]
        low, high = max(0.0, -z), max(0.0, z - config.WALL_HEIGHT_M)
        residuals[0] = (low + high) / POINT_BOUND_SIGMA_M
        if jacobians is not None and jacobians[0] is not None:
            jac = np.zeros(3)
            jac[2] = (int(z > config.WALL_HEIGHT_M) - int(z < 0)) / POINT_BOUND_SIGMA_M
            jacobians[0].reshape(-1)[:] = jac
        return True


class TurnCost(pyceres.CostFunction):
    """(centre_b - centre_a) in x, y over TURN_SIGMA_M; with ``sigma`` set, over that instead (the
    spawn prior). The Jacobian is numerical."""

    def __init__(self, sigma: float = TURN_SIGMA_M) -> None:
        super().__init__()
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([POSE_SIZE, POSE_SIZE])
        self.sigma = sigma

    def residual(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (centre_yaw(b)[0][:2] - centre_yaw(a)[0][:2]) / self.sigma

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        return numerical(self, parameters, residuals, jacobians)


class StraightCost(pyceres.CostFunction):
    """In image a's yaw frame, (d_along - ``expected``) / (STRAIGHT_ALONG_SIGMA_M sqrt(n)) and
    d_cross / STRAIGHT_CROSS_SIGMA_M for the centres a -> b. The Jacobian is numerical."""

    def __init__(self, expected: float, n: int) -> None:
        super().__init__()
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([POSE_SIZE, POSE_SIZE])
        self.expected, self.along_sigma = expected, STRAIGHT_ALONG_SIGMA_M * math.sqrt(n)

    def residual(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        centre_a, yaw = centre_yaw(a)
        d = centre_yaw(b)[0][:2] - centre_a[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                (c * d[0] + s * d[1] - self.expected) / self.along_sigma,
                (-s * d[0] + c * d[1]) / STRAIGHT_CROSS_SIGMA_M,
            ]
        )

    def Evaluate(self, parameters, residuals, jacobians) -> bool:  # noqa: N802
        return numerical(self, parameters, residuals, jacobians)


def numerical(cost, parameters, residuals, jacobians) -> bool:
    """Fills ``residuals`` and the central-difference ``jacobians`` of a two-pose ``cost``."""
    blocks = [np.array(parameters[0]), np.array(parameters[1])]
    residuals[:] = cost.residual(*blocks)
    for k in range(2):
        if jacobians is not None and jacobians[k] is not None:
            jac = np.zeros((len(residuals), POSE_SIZE))
            for i in range(POSE_SIZE):
                up, down = [b.copy() for b in blocks], [b.copy() for b in blocks]
                up[k][i] += 1e-6
                down[k][i] -= 1e-6
                jac[:, i] = (cost.residual(*up) - cost.residual(*down)) / 2e-6
            jacobians[k].reshape(-1)[:] = jac.ravel()
    return True


class ActionPriors:
    """The action priors of a model's registered images (see the module doc): per route the
    consecutive registered images with their pair's kind, built once from the image ids."""

    def __init__(self, model: pycolmap.Reconstruction, data: Path) -> None:
        step = json.loads((data / "motion.json").read_text())["FORWARD"]["dx"]
        self.turns, self.straights, self.spawns = [], [], []
        mixed = 0
        first = []
        for route in sorted({parse_name(im.name)[0] for im in posed(model)}):
            info = json.loads((data / f"traj_{route}" / "data_info.json").read_text())
            actions = {d["step"]: set(d["action"]) for d in info}
            members = sorted(
                (parse_name(im.name)[1], im.image_id)
                for im in posed(model)
                if parse_name(im.name)[0] == route
            )
            first.append(members[0][1])
            for (f, a), (g, b) in zip(members, members[1:], strict=False):
                ticks = set().union(*(actions[t] for t in range(f, g)))
                if ticks <= TURNS:
                    self.turns.append((a, b))
                elif ticks == {"FORWARD"} or ticks == {"BACKWARD"}:
                    sign = 1 if ticks == {"FORWARD"} else -1
                    self.straights.append((a, b, sign * (g - f) * step, g - f))
                else:
                    mixed += 1
        self.spawns = [(a, b) for i, a in enumerate(first) for b in first[i + 1 :]]
        print(
            f"action priors: {len(self.turns)} turn-only pairs, {len(self.straights)} straight, "
            f"{mixed} mixed (none), {len(self.spawns)} spawn pairs",
            flush=True,
        )

    def add(self, problem, model: pycolmap.Reconstruction, kept: list) -> None:
        """The residual blocks on ``problem``; the costs and loss to ``kept``."""
        pose = lambda i: model.images[i].frame.rig_from_world.params  # noqa: E731
        huber = pyceres.HuberLoss(1.0)
        kept.append(huber)
        for a, b in self.turns:
            cost = TurnCost()
            kept.append(cost)
            problem.add_residual_block(cost, None, [pose(a), pose(b)])
        for a, b, expected, n in self.straights:
            cost = StraightCost(expected, n)
            kept.append(cost)
            problem.add_residual_block(cost, huber, [pose(a), pose(b)])
        for a, b in self.spawns:
            cost = TurnCost(SPAWN_SIGMA_M)
            kept.append(cost)
            problem.add_residual_block(cost, None, [pose(a), pose(b)])


def bound_subset(model: pycolmap.Reconstruction) -> list[int]:
    """POINT_BOUND_SUBSET point ids spread evenly over x, y: the points of each POINT_BOUND_CELL_M
    cell in random order, taken by rank in their cell (all of them when there are fewer)."""
    ids = np.array(list(model.points3D))
    xy = np.array([model.points3D[i].xyz[:2] for i in ids])
    rng = np.random.default_rng(0)
    cell = np.floor(xy / POINT_BOUND_CELL_M).astype(np.int64)
    key = cell[:, 0] * 1_000_003 + cell[:, 1]
    order = rng.permutation(len(ids))
    order = order[np.argsort(key[order], kind="stable")]
    sorted_key = key[order]
    start = np.r_[0, np.flatnonzero(np.diff(sorted_key)) + 1]
    rank = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    chosen = order[np.argsort(rank, kind="stable")][:POINT_BOUND_SUBSET]
    return ids[chosen].tolist()


def add_point_bound(problem, model: pycolmap.Reconstruction, kept: list) -> None:
    """The point bound residuals of a fresh subset on ``problem``; the cost and loss to ``kept``."""
    cost, huber = PointBoundCost(), pyceres.HuberLoss(1.0)
    kept += [cost, huber]
    for i in bound_subset(model):
        problem.add_residual_block(cost, huber, [model.points3D[i].xyz])


def level_rotation(yaw: float) -> np.ndarray:
    """The world-to-camera rotation of a level camera (down is -z) heading ``yaw``."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])


def corrections(
    model: pycolmap.Reconstruction, angles: dict[int, float]
) -> tuple[dict[int, float], set[int]]:
    """Per registered image the yaw correction (radians): the confident images' wrap90(angle - model
    yaw) when within YAW_GATE_DEG, the others' interpolated over the frame index within their route,
    constant beyond the first and last kept image. Also the ids of the kept images."""
    gate = math.radians(config.YAW_GATE_DEG)
    kept = {
        i: c for i, a in angles.items() if abs(c := wrap90(a - model_yaw(model.images[i]))) < gate
    }
    print(
        "|c| of the kept images (deg): "
        + "  ".join(
            f"p{p} {np.percentile(np.degrees(np.abs(list(kept.values()))), p):.3f}"
            for p in (50, 90, 99)
        )
    )
    result = dict(kept)
    for route in {parse_name(im.name)[0] for im in posed(model)}:
        members = sorted(
            (parse_name(im.name)[1], im.image_id)
            for im in posed(model)
            if parse_name(im.name)[0] == route
        )
        known = [(f, kept[i]) for f, i in members if i in kept]
        assert known, f"route {route} has no kept image"
        frames, values = zip(*known, strict=True)
        for f, i in members:
            if i not in kept:
                result[i] = float(np.interp(f, frames, values))
    interpolated = len(result) - len(kept)
    print(f"kept {len(kept)} of {len(angles)} confident images; interpolated {interpolated}")
    return result, set(kept)


def set_rotations(model: pycolmap.Reconstruction, shift: dict[int, float]) -> dict[int, float]:
    """Levels every camera and adds ``shift`` to its yaw, the centres kept; each image's new yaw."""
    yaws = {}
    for im in posed(model):
        centre = im.projection_center()
        yaws[im.image_id] = model_yaw(im) + shift[im.image_id]
        rot = level_rotation(yaws[im.image_id])
        im.frame.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(rot), -rot @ centre)
    return yaws


def adjuster(model: pycolmap.Reconstruction, constant_rotation: bool):
    """pycolmap's default adjuster of ``model``, intrinsics fixed, Huber 1 px, one thread for the
    Python cost functions."""
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = False
    options.refine_principal_point = False
    options.refine_extra_params = False
    options.refine_sensor_from_rig = False
    options.constant_rig_from_world_rotation = constant_rotation
    options.ceres.use_gpu = False
    options.ceres.loss_function_type = pycolmap.LossFunctionType.HUBER
    options.ceres.loss_function_scale = 1.0
    options.ceres.solver_options.max_num_iterations = config.BA_MAX_ITERATIONS
    options.ceres.solver_options.num_threads = 1
    options.ceres.min_num_residuals_for_cpu_multi_threading = 2**31 - 1
    ba_config = pycolmap.BundleAdjustmentConfig()
    for im in posed(model):
        ba_config.add_image(im.image_id)
    for camera_id in model.cameras:
        ba_config.set_constant_cam_intrinsics(camera_id)
    return pycolmap.create_default_ceres_bundle_adjuster(options, ba_config, model)


def free_adjust(
    model: pycolmap.Reconstruction,
    yaws: dict[int, float],
    gauge: tuple[int, int],
    distance: float,
    bound: bool,
    priors: ActionPriors | None = None,
) -> float:
    """One bundle adjustment with the rotations free: per image the height prior, the level
    residuals and the yaw residual towards ``yaws`` (only for its images); the first image of
    route 0 (``gauge[0]``) held in x, y, yaw and its distance to ``gauge[1]`` held at
    ``distance``. Its final cost."""
    ba = adjuster(model, False)
    problem = ba.problem
    covariance = np.diag([LOOSE_XY_M**2, LOOSE_XY_M**2, config.HEIGHT_SIGMA_M**2])
    kept = []  # the cost functions live as long as the problem
    for im in posed(model):
        pose = im.frame.rig_from_world.params
        prior = [*im.projection_center()[:2], config.CAMERA_HEIGHT_M]
        costs = [cost_functions.AbsolutePosePositionPriorCost(covariance, prior), LevelCost()]
        if im.image_id in yaws:
            costs.append(YawCost(yaws[im.image_id]))
        if im.image_id == gauge[0]:
            centre, yaw = centre_yaw(np.array(pose))
            costs.append(GaugeCost(centre[0], centre[1], yaw))
        for cost in costs:
            problem.add_residual_block(cost, None, [pose])
        kept += costs
    cost = DistanceCost(distance)
    kept.append(cost)
    problem.add_residual_block(
        cost,
        None,
        [model.images[g].frame.rig_from_world.params for g in gauge],
    )
    if bound:
        add_point_bound(problem, model, kept)
    if priors is not None:
        priors.add(problem, model, kept)
    return ba.solve().ceres_summary.final_cost


def fixed_adjust(
    model: pycolmap.Reconstruction, bound: bool, priors: ActionPriors | None = None
) -> float:
    """One bundle adjustment with the rotations constant: the reprojection only (and the point
    bound). Its final cost."""
    ba = adjuster(model, True)
    kept = []
    if bound:
        add_point_bound(ba.problem, model, kept)
    if priors is not None:
        priors.add(ba.problem, model, kept)
    return ba.solve().ceres_summary.final_cost


def report(
    label: str,
    model: pycolmap.Reconstruction,
    cost: float | None,
    yaws: dict[int, float],
    t0: float,
) -> None:
    model.update_point_3d_errors()
    _, tilt = camera_stats(model)
    errors = np.array([p.error for p in model.points3D.values()])
    behind = errors > BEHIND_ERROR
    z = np.array([pt.xyz[2] for pt in model.points3D.values()])
    outside = np.mean((z < 0) | (z > config.WALL_HEIGHT_M))
    prior = np.abs(
        [
            YawCost(yaws[im.image_id]).residual(np.array(im.frame.rig_from_world.params))
            for im in posed(model)
            if im.image_id in yaws
        ]
    )
    cost_text = "-" if cost is None else f"{cost:.4g}"
    print(
        f"{label:>10s}  cost {cost_text:>10s}  points {model.num_points3D():6d} "
        f"({behind.sum()} behind a camera)  reproj {errors[~behind].mean():.3f} px  "
        f"tilt p50 {np.percentile(tilt, 50):.3f} p90 {np.percentile(tilt, 90):.3f} deg  "
        f"yaw prior residual p50 {np.percentile(prior, 50):.3f} p90 {np.percentile(prior, 90):.3f}"
        f" sigma  point z p1 {np.percentile(z, 1):.3f} p50 {np.percentile(z, 50):.3f} "
        f"p99 {np.percentile(z, 99):.3f} m, outside [0, {config.WALL_HEIGHT_M}] {outside:.4f}  "
        f"({time.perf_counter() - t0:.0f} s)",
        flush=True,
    )


def farthest_images(model: pycolmap.Reconstruction, route: int) -> tuple[int, int]:
    """The ids of the two posed images of ``route`` whose centres are farthest apart, the earlier
    frame first."""
    images = sorted(
        (im for im in posed(model) if parse_name(im.name)[0] == route),
        key=lambda im: parse_name(im.name)[1],
    )
    centres = np.array([im.projection_center() for im in images])
    apart = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    i, j = sorted(int(v) for v in np.unravel_index(np.argmax(apart), apart.shape))
    return images[i].image_id, images[j].image_id


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path(DEFAULT))
    p.add_argument("--input", default="global", help="start from sparse/<input>/0")
    p.add_argument("--database", default="database.db")
    p.add_argument("--point-bound", action="store_true")
    p.add_argument("--action-priors", action="store_true")
    p.add_argument("--yaw-prior", choices=["confident", "all"], default="confident")
    args = p.parse_args()
    root = args.data / "colmap"
    t0 = time.perf_counter()

    model = pycolmap.Reconstruction(root / "sparse" / args.input / "0")
    with np.load(args.data / MAP_NAME) as saved:
        agent = [saved[f"poses_{r}"] for r in range(len([k for k in saved.files if "poses_" in k]))]
    align_to_map(model, agent)
    angles = manhattan_angles(model, root / "images")
    theta, resultant = align_axes(model, angles)
    print(
        f"Manhattan angles: {len(angles)} of {len(posed(model))} images; axes turned by "
        f"{-math.degrees(theta):.3f} deg (mean resultant {resultant:.3f})",
        flush=True,
    )

    shift, kept = corrections(model, angles)
    all_yaws = set_rotations(model, shift)
    yaws = all_yaws if args.yaw_prior == "all" else {i: all_yaws[i] for i in kept}
    report("rotations", model, None, yaws, t0)

    priors = ActionPriors(model, args.data) if args.action_priors else None
    with pycolmap.Database.open(root / args.database) as db:
        cache = pycolmap.DatabaseCache.create(db, pycolmap.DatabaseCacheOptions())
        for n in range(1, config.BA_ROUNDS + 1):
            report(f"fixed BA {n}", model, fixed_adjust(model, args.point_bound, priors), yaws, t0)
            retriangulate(model, cache)
            report(f"fixed re {n}", model, None, yaws, t0)

        gauge = farthest_images(model, 0)
        distance = float(
            np.linalg.norm(
                model.images[gauge[0]].projection_center()
                - model.images[gauge[1]].projection_center()
            )
        )
        print(f"scale held: route 0's farthest images are {distance:.4f} m apart", flush=True)
        for n in range(1, FREE_ROUNDS + 1):
            cost = free_adjust(model, yaws, gauge, distance, args.point_bound, priors)
            report(f"free BA {n}", model, cost, yaws, t0)
            if n < FREE_ROUNDS:
                retriangulate(model, cache)
                report(f"free re {n}", model, None, yaws, t0)
    pycolmap.ObservationManager(model).filter_all_points3D(config.FILTER_PX, 0.0)
    report("filtered", model, None, yaws, t0)

    name = (args.input if args.input != "global" else "global") + "_manhattan"
    name += "_bound" if args.point_bound else ""
    out = root / "sparse" / (name + "_actions" if args.action_priors else name)
    shutil.rmtree(out, ignore_errors=True)
    (out / "0").mkdir(parents=True)
    model.write(out / "0")
    print(f"{out / '0'}: {model.num_reg_images()} images, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
