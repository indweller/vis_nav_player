"""
Evaluates a COLMAP model (colmap_nav/build_model.py) against a recording's ground truth.

    uv run source/eval/eval_colmap_model.py --mapper global
    uv run source/eval/eval_colmap_model.py --data data/eval/dev_like/10-c1 --mapper incremental
    uv run source/eval/eval_colmap_model.py --model global_level

Truth is in the frame of route 0 frame 0, the map agent's frame. Prints the coverage (models,
registered fraction per route, true 0.2 m cells holding a registered image, points, track length,
reprojection error); the largest model's planar poses fitted by a robust Sim(3) (a) to the map
agent's frozen poses and (b) to the truth, and the map agent's poses without a fit, each against
the truth (position in m, yaw in degrees, over the images of the largest model); the error of the
relative position of image pairs within 0.25 m of each other, from different routes and, in one
route, more than 300 frames apart. Plots to results/colmap/<data name>/<model>.png.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from colmap_nav.align import (
    camera_arrays,
    fit_plane,
    heights,
    parse_name,
    planar_poses,
    plane_coordinates,
    robust_sim2,
    tilt_degrees,
)
from frozen_map import MAP_NAME
from scipy.spatial import cKDTree

DEFAULT = "data/eval/dev_like/10-c1"
CELL_M = 0.2
PAIR_M = 0.25
REVISIT_FRAMES = 300
HEIGHT_BAND_M = 0.05
PERCENTILES = (50, 90, 99)


def truth_of(data: Path) -> list[np.ndarray]:
    """Per route, the true ``(frames, 3)`` world poses."""
    paths = sorted(data.glob("traj_*"), key=lambda p: int(p.name.split("_")[1]))
    return [np.array(json.loads((p / "poses.json").read_text())) for p in paths]


def to_spawn(poses: np.ndarray, spawn_truth: np.ndarray) -> np.ndarray:
    """World ``(n, 3)`` poses in the frame of the world pose ``spawn_truth``."""
    c, s = math.cos(spawn_truth[2]), math.sin(spawn_truth[2])
    d = poses[:, :2] - spawn_truth[:2]
    yaw = poses[:, 2] - spawn_truth[2]
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], yaw])


def quantiles(v: np.ndarray) -> str:
    if not len(v):
        return "      -       -       -       -"
    return " ".join(f"{x:7.3f}" for x in [*np.percentile(v, PERCENTILES), v.max()])


def table(title: str, rows: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Rows of (position error, yaw error): p50 p90 p99 max."""
    print(f"\n{title}")
    print(f"{'':12s}{'n':>6s}  {'position (m)':^31s}  {'yaw (deg)':^31s}")
    head = f"{'p50':>7s} {'p90':>7s} {'p99':>7s} {'max':>7s}"
    print(f"{'':12s}{'':>6s}  {head}  {head}")
    for label, (pos, yaw) in rows.items():
        print(f"{label:12s}{len(pos):6d}  {quantiles(pos)}  {quantiles(yaw)}")


def errors(est: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.hypot(*(est[:, :2] - truth[:, :2]).T)
    yaw = np.degrees(np.abs((est[:, 2] - truth[:, 2] + math.pi) % (2 * math.pi) - math.pi))
    return pos, yaw


def rows_of(est: np.ndarray, truth: np.ndarray, route: np.ndarray) -> dict:
    pos, yaw = errors(est, truth)
    rows = {"all": (pos, yaw)}
    for r in sorted(set(route.tolist())):
        rows[f"route {r}"] = (pos[route == r], yaw[route == r])
    return rows


def pair_errors(
    est: np.ndarray, truth: np.ndarray, route: np.ndarray, frame: np.ndarray
) -> dict[str, np.ndarray]:
    """Error of the estimated relative position of image pairs within PAIR_M (truth): from
    different routes, and in one route more than REVISIT_FRAMES apart."""
    pairs = cKDTree(truth[:, :2]).query_pairs(PAIR_M, output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    kinds = {
        "cross-route": route[i] != route[j],
        "revisit": (route[i] == route[j]) & (np.abs(frame[i] - frame[j]) > REVISIT_FRAMES),
    }
    d = (est[j, :2] - est[i, :2]) - (truth[j, :2] - truth[i, :2])
    return {k: np.hypot(*d[m].T) for k, m in kinds.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path(DEFAULT))
    p.add_argument("--mapper", choices=["global", "incremental"], default="global")
    p.add_argument(
        "--model",
        help="folder under colmap/sparse to evaluate (default: the mapper's); the mapper's "
        "frames_<mapper>.npz gives the frames",
    )
    args = p.parse_args()
    root = args.data / "colmap"
    name = args.model or args.mapper
    sparse = root / "sparse" / name
    models = {int(d.name): pycolmap.Reconstruction(d) for d in sparse.iterdir() if d.name.isdigit()}
    if not models:
        raise SystemExit(f"no model in {sparse}: run colmap_nav/build_model.py")
    with np.load(root / f"frames_{args.mapper}.npz") as saved:
        all_route = saved["route"]

    world = truth_of(args.data)
    truth = [to_spawn(w, world[0][0]) for w in world]
    with np.load(args.data / MAP_NAME) as saved:
        agent = [saved[f"poses_{r}"] for r in range(len(world))]

    # Coverage.
    counts = {m: rec.num_reg_images() for m, rec in sorted(models.items())}
    best = max(counts, key=counts.get)
    model = models[best]
    print(f"{args.data} [{name}]: {len(counts)} models, registered images {counts}")
    names, centres, forward, down = camera_arrays(im for im in model.images.values() if im.has_pose)
    rf = np.array([parse_name(n) for n in names])
    route, frame = rf[:, 0], rf[:, 1]
    plane = fit_plane(centres, down)
    tilt = tilt_degrees(plane, down)
    print(
        f"largest model {best}: camera -y to plane up: p50 {np.percentile(tilt, 50):.2f} "
        f"p90 {np.percentile(tilt, 90):.2f} deg"
    )
    for r in range(len(world)):
        print(
            f"  route {r}: registered {(route == r).sum()} / {(all_route == r).sum()} "
            f"= {(route == r).sum() / (all_route == r).sum():.3f}"
        )
    cells = lambda xy: {tuple(c) for c in np.round(xy / CELL_M).astype(int)}  # noqa: E731
    visited = cells(np.concatenate([w[:, :2] for w in world]))
    held = cells(np.array([world[r][f][:2] for r, f in zip(route, frame, strict=True)]))
    print(
        f"true visited {CELL_M} m cells holding a registered image: {len(held & visited)} / "
        f"{len(visited)} = {len(held & visited) / len(visited):.3f}"
    )
    print(
        f"3D points {model.num_points3D()}  "
        f"mean track length {model.compute_mean_track_length():.2f}"
        f"  mean reprojection error {model.compute_mean_reprojection_error():.3f} px"
    )

    truth_at = np.array([truth[r][f] for r, f in zip(route, frame, strict=True)])
    agent_at = np.array([agent[r][f] for r, f in zip(route, frame, strict=True)])
    planar = planar_poses(plane, centres, forward)
    fits = {
        "A": robust_sim2(planar[:, :2], agent_at[:, :2]),
        "B": robust_sim2(planar[:, :2], truth_at[:, :2]),
    }
    aligned = {k: s.poses(planar) for k, s in fits.items()}
    for k, what in (("A", "the map agent's poses"), ("B", "the truth")):
        print(
            f"({k}) Sim(3) to {what}: scale {fits[k].scale:.4f}, "
            f"inlier fraction {fits[k].inliers.mean():.3f}"
        )

    table(
        "COLMAP (A), aligned to the map agent, against the truth",
        rows_of(aligned["A"], truth_at, route),
    )
    table(
        "COLMAP (B), aligned to the truth, against the truth",
        rows_of(aligned["B"], truth_at, route),
    )
    table("Map agent's frozen poses against the truth, no fit", rows_of(agent_at, truth_at, route))
    rigid = robust_sim2(agent_at[:, :2], truth_at[:, :2], with_scale=False)
    angle = math.degrees(math.atan2(rigid.r[1, 0], rigid.r[0, 0]))
    print(
        f"\nrigid 2D fit of the map agent's poses to the truth: inlier fraction "
        f"{rigid.inliers.mean():.3f}, rotation {angle:.3f} deg, "
        f"shift ({rigid.t[0]:.3f}, {rigid.t[1]:.3f}) m"
    )
    table(
        "Map agent's frozen poses against the truth, robust rigid fit",
        rows_of(rigid.poses(agent_at), truth_at, route),
    )

    print(
        f"\nRelative position error (m) of image pairs within {PAIR_M} m "
        f"(truth), {len(route)} images"
    )
    print(f"{'':20s}{'pairs':>8s}  {'p50':>7s} {'p90':>7s} {'p99':>7s} {'max':>7s}")
    for label, est in (
        ("COLMAP A", aligned["A"]),
        ("COLMAP B", aligned["B"]),
        ("map agent", agent_at),
    ):
        for kind, e in pair_errors(est, truth_at, route, frame).items():
            print(f"{label + ' ' + kind:20s}{len(e):8d}  {quantiles(e)}")

    # Plot: points near the camera height, cameras by error (A), true trajectories.
    pts = np.array([pt.xyz for pt in model.points3D.values()])
    h = heights(plane, pts)
    near = np.abs(h - np.median(heights(plane, centres))) <= HEIGHT_BAND_M / fits["A"].scale
    xy = fits["A"].points(plane_coordinates(plane, pts[near]))
    pos_a, _ = errors(aligned["A"], truth_at)
    fig, ax = plt.subplots(figsize=(11, 10))
    for t in truth:
        ax.plot(t[:, 0], t[:, 1], color="0.8", lw=0.6, zorder=1)
    ax.scatter(*xy.T, s=0.3, c="0.55", linewidths=0, zorder=2, rasterized=True)
    sc = ax.scatter(
        *aligned["A"][:, :2].T,
        s=5,
        c=pos_a,
        cmap="magma_r",
        vmax=np.percentile(pos_a, 99),
        zorder=3,
    )
    fig.colorbar(sc, ax=ax, shrink=0.7, label="position error to the truth, alignment A (m)")
    ax.set_aspect("equal")
    ax.set_title(
        f"{args.data.name} {name}: {near.sum()} points within "
        f"{HEIGHT_BAND_M} m of the camera height"
    )
    out = Path("results/colmap") / args.data.name / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nplot: {out}")


if __name__ == "__main__":
    main()
