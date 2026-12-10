"""
Compares a COLMAP model (colmap_nav/build_model.py, manhattan_mapper.py) with the map agent's map.

    uv run source/eval/compare_maps.py --data <dir> --model global_manhattan_bound_actions

The model is aligned to the map agent's frame (alignment A, as colmap_nav.colmap_map.ColmapMap
does); both are compared at the registered stride images.

a. Global: the Sim(3) scale and inlier fraction of the alignment, the per-image position and yaw
   difference (all and per route), and the runs of consecutive stride images more than 1 m off.
b. Local consistency: image pairs from different passes (another route, or one route more than
   REVISIT_FRAMES apart) within PAIR_M by the map agent's poses: |model distance - map agent
   distance| overall and per 1 m x 1 m cell.
c. Referee: for up to REFEREE_PAIRS database pairs from different passes with at least
   MIN_INLIERS two-view inliers, sampled evenly over the maze's 1 m cells, a rigid relative pose
   fitted on the two frames' ranged wall points as mapping.verify does for loop closures; each
   map's relative pose of the pair against the fit.
d. results/colmap/<data name>/compare_<model>.png: both maps' camera positions by route on their
   occupancy grids, and the local-consistency heat map.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import frozen_map
import geometry
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from colmap_nav import config
from colmap_nav.align import (
    camera_arrays,
    fit_plane,
    parse_name,
    planar_poses,
    robust_sim2,
)
from colmap_nav.colmap_map import ColmapMap
from colmap_nav.planar_ba import posed
from geometry import FloorMask, between, epipolar_inliers, match_features, relative_pose, wrap
from scipy.spatial import cKDTree

DEFAULT = "data/8869523a7415"
PAIR_M = 0.5
REVISIT_FRAMES = 300
OFF_M = 1.0
"""An image this far from the map agent's pose is off."""
CELL_M = 1.0
REFEREE_PAIRS = 3000
MIN_INLIERS = 30
"""Two-view inliers a database pair needs (mapping.MIN_SIFT_INLIERS)."""
PERCENTILES = (50, 90, 99)
HEAD = f"{'p50':>7s} {'p90':>7s} {'p99':>7s} {'max':>7s}"


def quantiles(v: np.ndarray) -> str:
    if not len(v):
        return "      -       -       -       -"
    return " ".join(f"{x:7.3f}" for x in [*np.percentile(v, PERCENTILES), v.max()])


def errors(est: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.hypot(*(est[:, :2] - truth[:, :2]).T)
    yaw = np.degrees(np.abs((est[:, 2] - truth[:, 2] + math.pi) % (2 * math.pi) - math.pi))
    return pos, yaw


def different_pass(route: np.ndarray, frame: np.ndarray, i: np.ndarray, j: np.ndarray):
    return (route[i] != route[j]) | (np.abs(frame[i] - frame[j]) > REVISIT_FRAMES)


def alignment(data: Path, model: str, agent: list[np.ndarray]) -> tuple[float, float]:
    """The scale and inlier fraction of the robust Sim(3) of the model's planar poses to the map
    agent's, as planar_ba.align_to_map fits it."""
    recon = pycolmap.Reconstruction(data / "colmap" / "sparse" / model / "0")
    names, centres, forward, down = camera_arrays(posed(recon))
    planar = planar_poses(fit_plane(centres, down), centres, forward)
    target = np.array([agent[r][f][:2] for r, f in map(parse_name, names)])
    sim = robust_sim2(planar[:, :2], target)
    return sim.scale, float(sim.inliers.mean())


def runs(cm: ColmapMap, off: np.ndarray, stride: int) -> list[str]:
    """Per route, the runs of consecutive stride images with ``off`` set."""
    out = []
    for r in range(len(cm.poses)):
        rows = np.flatnonzero(cm.route == r)
        rows = rows[np.argsort(cm.frame[rows])]
        run: list[int] = []
        for n in [*rows, -1]:
            if n >= 0 and off[n] and (not run or cm.frame[n] - cm.frame[run[-1]] == stride):
                run.append(n)
                continue
            if run:
                out.append(
                    f"  route {r}: frames {cm.frame[run[0]]}-{cm.frame[run[-1]]} "
                    f"({len(run)} images)"
                )
            run = [n] if n >= 0 and off[n] else []
    return out


def sample_pairs(
    pairs: np.ndarray, xy: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Up to ``count`` of ``pairs`` drawn evenly over the CELL_M cells of their midpoints: a
    round robin over the cells, each giving a random pair of its own per turn."""
    mid = (xy[pairs[:, 0]] + xy[pairs[:, 1]]) / 2
    cell = np.floor(mid / CELL_M).astype(int)
    _, label = np.unique(cell, axis=0, return_inverse=True)
    queues = [rng.permutation(np.flatnonzero(label.ravel() == c)) for c in range(label.max() + 1)]
    chosen: list[int] = []
    for turn in range(max(len(q) for q in queues)):
        for q in queues:
            if turn < len(q) and len(chosen) < count:
                chosen.append(int(q[turn]))
    return pairs[chosen]


def verified_pairs(data: Path, cm: ColmapMap, agent_xy: np.ndarray) -> np.ndarray:
    """``(n, 2)`` rows of ColmapMap images of the database pairs from different passes with at
    least MIN_INLIERS two-view inliers."""
    row = {(r, f): n for n, (r, f) in enumerate(zip(cm.route, cm.frame, strict=True))}
    with pycolmap.Database.open(data / "colmap" / "database.db") as db:
        key = {im.image_id: parse_name(im.name) for im in db.read_all_images()}
        found = []
        ids, geometries = db.read_two_view_geometries()
        for pair_id, tvg in zip(ids, geometries, strict=True):
            a, b = pycolmap.pair_id_to_image_pair(pair_id)
            if len(tvg.inlier_matches) >= MIN_INLIERS and key[a] in row and key[b] in row:
                found.append((row[key[a]], row[key[b]]))
    pairs = np.array(sorted(found)).reshape(-1, 2)
    return pairs[different_pass(cm.route, cm.frame, pairs[:, 0], pairs[:, 1])]


def referee(
    store: frozen_map.FrozenMap, cm: ColmapMap, agent: np.ndarray, pairs: np.ndarray
) -> dict[str, np.ndarray]:
    """Per pair that fits, the position (m) and yaw (degrees) error of the map agent's and the
    model's relative pose of the second image in the first's frame against the wall-point fit."""
    rng = np.random.default_rng(0)
    views: dict[tuple[int, int], geometry.WallView] = {}

    def view(n: int) -> geometry.WallView:
        key = (int(cm.route[n]), int(cm.frame[n]))
        if key not in views:
            views[key] = store.sift.view(*key)
        return views[key]

    out: dict[str, list[float]] = {k: [] for k in ("agent_m", "agent_deg", "model_m", "model_deg")}
    for i, j in pairs:
        va, vb = view(i), view(j)
        matches = match_features(va, vb)
        if len(matches) < MIN_INLIERS:
            continue
        inliers = epipolar_inliers(va, vb, matches)
        if inliers.sum() < MIN_INLIERS:
            continue
        fit = relative_pose(va, vb, matches[inliers], rng)
        if fit is None:
            continue
        for name, poses in (("agent", agent), ("model", cm.pose_array)):
            rel = between(tuple(poses[i]), tuple(poses[j]))
            out[f"{name}_m"].append(math.hypot(rel[0] - fit[0][0], rel[1] - fit[0][1]))
            out[f"{name}_deg"].append(abs(math.degrees(wrap(rel[2] - fit[0][2]))))
    return {k: np.array(v) for k, v in out.items()}


def draw_map(ax, xy, route, grid_cells, origin, res, title) -> None:
    n = grid_cells.shape[0]
    extent = [origin[0], origin[0] + n * res, origin[1], origin[1] + n * res]
    ax.imshow(~grid_cells, cmap="gray", origin="lower", extent=extent, vmin=-1, vmax=1.5)
    scatter = ax.scatter(xy[:, 0], xy[:, 1], c=route, cmap="tab10", vmin=0, vmax=9, s=3)
    ax.set(title=title, aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.legend(
        *[scatter.legend_elements()[0], [f"route {r}" for r in sorted(set(route.tolist()))]],
        loc="upper right",
        fontsize=7,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path(DEFAULT))
    p.add_argument("--model", required=True, help="folder under <data>/colmap/sparse")
    args = p.parse_args()
    data = args.data
    stride = config.frame_stride(data)

    cm = ColmapMap(data, args.model)
    floor = FloorMask.load(geometry.FLOOR_MASK_PATH)
    store, _ = frozen_map.get(data, dict(geometry.CAMERA), floor)
    agent_poses = np.array([store.poses[r][f] for r, f in zip(cm.route, cm.frame, strict=True)])
    stride_images = [len(range(0, len(p), stride)) for p in store.poses]
    scale, inlier_fraction = alignment(data, args.model, store.poses)
    print(f"{data} [{args.model}]")

    # a. Global.
    print(
        f"\na. alignment A: Sim(3) scale {scale:.4f}, inlier fraction {inlier_fraction:.3f}; "
        f"registered "
        + ", ".join(f"route {r} {(cm.route == r).sum()}/{n}" for r, n in enumerate(stride_images))
    )
    pos, yaw = errors(cm.pose_array, agent_poses)
    print(f"{'':10s}{'n':>6s}  {'position (m)':^31s}  {'yaw (deg)':^31s}")
    print(f"{'':10s}{'':>6s}  {HEAD}  {HEAD}")
    print(f"{'all':10s}{len(pos):6d}  {quantiles(pos)}  {quantiles(yaw)}")
    for r in range(len(cm.poses)):
        m = cm.route == r
        print(f"{f'route {r}':10s}{m.sum():6d}  {quantiles(pos[m])}  {quantiles(yaw[m])}")
    off = runs(cm, pos > OFF_M, stride)
    print(f"images more than {OFF_M:g} m off: {int((pos > OFF_M).sum())}, runs:")
    print("\n".join(off) if off else "  none")

    # b. Local consistency.
    near = cKDTree(agent_poses[:, :2]).query_pairs(PAIR_M, output_type="ndarray")
    near = near[different_pass(cm.route, cm.frame, near[:, 0], near[:, 1])]
    i, j = near[:, 0], near[:, 1]
    gap = np.abs(
        np.hypot(*(cm.xy[i] - cm.xy[j]).T) - np.hypot(*(agent_poses[i, :2] - agent_poses[j, :2]).T)
    )
    print(
        f"\nb. pairs from different passes within {PAIR_M} m by the map agent: {len(near)}; "
        f"|model distance - map agent distance| (m)"
    )
    print(f"{'':10s}{'pairs':>6s}  {HEAD}")
    print(f"{'all':10s}{len(gap):6d}  {quantiles(gap)}")
    mid = np.floor((agent_poses[i, :2] + agent_poses[j, :2]) / 2 / CELL_M).astype(int)
    cells = np.unique(mid, axis=0)
    low = cells.min(axis=0)
    shape = cells.max(axis=0) - low + 1
    heat = np.full(shape[::-1], np.nan)
    print(f"per {CELL_M:g} m cell (x, y):")
    for cx, cy in cells:
        g = gap[(mid == (cx, cy)).all(axis=1)]
        heat[cy - low[1], cx - low[0]] = np.percentile(g, 90)
        print(f"  ({cx:3d}, {cy:3d}) {len(g):6d}  {quantiles(g)}")

    # c. Referee.
    candidates = verified_pairs(data, cm, agent_poses[:, :2])
    chosen = sample_pairs(candidates, agent_poses[:, :2], REFEREE_PAIRS, np.random.default_rng(0))
    result = referee(store, cm, agent_poses, chosen)
    print(
        f"\nc. referee: {len(candidates)} verified database pairs from different passes "
        f"(>= {MIN_INLIERS} inliers), {len(chosen)} sampled, wall-point fit succeeded on "
        f"{len(result['agent_m'])}"
    )
    print(f"{'':10s}{'position (m)':^23s}  {'yaw (deg)':^23s}")
    print(f"{'':10s}{'p50':>7s} {'p90':>7s} {'max':>7s}  {'p50':>7s} {'p90':>7s} {'max':>7s}")
    for name in ("agent", "model"):
        cols = []
        for unit in ("m", "deg"):
            v = result[f"{name}_{unit}"]
            cols.append(" ".join(f"{x:7.3f}" for x in [*np.percentile(v, [50, 90]), v.max()]))
        print(f"{name:10s}{cols[0]}  {cols[1]}")

    # d. Plot.
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    og = store.grid
    draw_map(
        axes[0],
        agent_poses[:, :2],
        cm.route,
        og.occupied(),
        og.origin,
        og.res,
        "map agent (registered stride images)",
    )
    draw_map(
        axes[1],
        cm.xy,
        cm.route,
        cm.grid.occupied(),
        cm.grid.origin,
        cm.grid.res,
        f"COLMAP {args.model}",
    )
    extent = [low[0], low[0] + shape[0], low[1], low[1] + shape[1]]
    shown = axes[2].imshow(heat, origin="lower", extent=extent, cmap="viridis")
    fig.colorbar(shown, ax=axes[2], label="p90 |model - map agent distance| (m)")
    axes[2].set(title=f"local consistency, pairs within {PAIR_M} m", xlabel="x (m)")
    both = np.concatenate([agent_poses[:, :2], cm.xy])
    for ax in axes[:2]:
        ax.set(xlim=(both[:, 0].min() - 0.5, both[:, 0].max() + 0.5))
        ax.set(ylim=(both[:, 1].min() - 0.5, both[:, 1].max() + 0.5))
    out = Path("results/colmap") / data.name / f"compare_{args.model}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
