"""
Plots of atlas builds of one recording aligned onto a reference build (no rebuilds).

    uv run source/eval/eval_orb_overlay.py --suffix _a1 _a3 --reference _a2

Per build, the floor-plane similarity of eval_orb_frame_fit (scale, rotation, translation; the best
FIT_KEEP of the residuals refitted) of its per-frame poses (``frame_pose``) onto the reference's, on
the frames tracked in both builds' spawn maps. Written to --out:

    overlay<suffix>_on<ref>.png  the reference's trajectory in grey, the aligned build's by route,
                                 a line from the aligned frame to the reference's every
                                 LINK_FRAMES frames, both goal poses and the spawn
    walls<suffix>_on<ref>.png    the spawn maps' points between the planner's wall heights, the
                                 reference's grey, the aligned build's coloured
    residual<suffix>.png         the reference's trajectory coloured by the frame's residual (m),
                                 one colour scale for all builds

The goals are read from <out>/goal<suffix>.txt, the output of orbslam_nav/orb_map_agent.py
--test-local --atlas-suffix <suffix>.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from eval_orb_frame_fit import FIT_KEEP, similarity
from geometry import CAMERA_HEIGHT
from matplotlib.lines import Line2D
from orbslam_nav import config
from orbslam_nav.build_map import frame_of
from orbslam_nav.frames import origin
from orbslam_nav.planner import MAX_HEIGHT_M, MIN_HEIGHT_M

LINK_FRAMES = 50
GOAL = re.compile(r"goal pose \(spawn frame\): \(([-\d.]+), ([-\d.]+)\) (-?\d+) deg")
ROUTE_COLOURS = ["#0072B2", "#D55E00", "#009E73"]
BUILD, REFERENCE = "#D55E00", "#999999"


class Build(NamedTuple):
    index: np.ndarray
    """Global frame index (routes back to back) of each tracked frame."""
    route: np.ndarray
    frame: np.ndarray
    pose: np.ndarray
    """``(n, 3)`` spawn-frame planar poses of the frames tracked in the spawn map."""
    walls: np.ndarray
    """``(m, 2)`` spawn-frame positions of the spawn map's points at wall height."""


def load(data: Path, suffix: str) -> Build:
    with np.load(data / f"orb_map{suffix}.npz") as saved:
        tcw0 = origin(saved["kf_time"], saved["kf_tcw"])
        spawn_map = saved["kf_map"][int(np.argmin(saved["kf_time"]))]
        keep = saved["frame_map"] == spawn_map
        time, pose = saved["frame_time"][keep], saved["frame_pose"][keep]
        route, frame = frame_of(time, saved["lengths"])
        cam = saved["points"][saved["point_map"] == spawn_map] @ tcw0[:3, :3].T + tcw0[:3, 3]
    height = CAMERA_HEIGHT - cam[:, 1]
    wall = cam[(height >= MIN_HEIGHT_M) & (height <= MAX_HEIGHT_M)]
    index = np.rint(time / config.DT).astype(int)
    return Build(index, route, frame, pose, np.column_stack([wall[:, 2], -wall[:, 0]]))


def goal(out: Path, suffix: str) -> complex:
    """The goal pose of the log, ``x + iy`` (yaw is in the log's degrees, not needed)."""
    x, y, _ = GOAL.search((out / f"goal{suffix}.txt").read_text()).groups()
    return complex(float(x), float(y))


def fit(z: np.ndarray, w: np.ndarray) -> tuple[complex, complex]:
    a, b = similarity(z, w)
    inner = np.argsort(np.abs(a * z + b - w))[: int(FIT_KEEP * len(z))]
    return similarity(z[inner], w[inner])


def xy(pose: np.ndarray) -> np.ndarray:
    return pose[:, 0] + 1j * pose[:, 1]


def frame(ax, title: str) -> None:
    ax.set(title=title, aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.grid(alpha=0.2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/fa948e96c322"))
    p.add_argument("--reference", default="_a2")
    p.add_argument("--suffix", nargs="+", default=["_a1", "_a3"])
    p.add_argument("--out", type=Path, default=Path("results/orbslam/eval/fa948"))
    args = p.parse_args()
    ref = load(args.data, args.reference)
    ref_at = {int(i): n for n, i in enumerate(ref.index)}
    ref_goal = goal(args.out, args.reference)

    aligned = {}
    for suffix in args.suffix:
        b = load(args.data, suffix)
        rows = np.array([n for n, i in enumerate(b.index) if int(i) in ref_at])
        match = np.array([ref_at[int(b.index[n])] for n in rows])
        a, t = fit(xy(b.pose[rows]), xy(ref.pose[match]))
        residual = np.abs(a * xy(b.pose[rows]) + t - xy(ref.pose[match]))
        print(
            f"{suffix}: {len(rows)} common frames, scale {abs(a):.3f}, "
            f"rotation {math.degrees(np.angle(a)):.1f} deg, residual m: median "
            f"{np.median(residual):.3f} p90 {np.percentile(residual, 90):.3f} "
            f"max {residual.max():.3f}"
        )
        aligned[suffix] = (b, a, t, rows, match, residual)
    vmax = max(np.percentile(r[5], 99) for r in aligned.values())

    ref_z = xy(ref.pose)
    for suffix, (b, a, t, rows, match, residual) in aligned.items():
        z = a * xy(b.pose) + t
        name = f"{suffix}_on{args.reference}"

        fig, ax = plt.subplots(figsize=(10, 9))
        ax.scatter(ref_z.real, ref_z.imag, s=1, c=REFERENCE)
        for r in sorted(set(b.route.tolist())):
            m = b.route == r
            ax.scatter(z.real[m], z.imag[m], s=1, c=ROUTE_COLOURS[r])
        common = np.flatnonzero(b.frame[rows] % LINK_FRAMES == 0)
        for n, k in zip(rows[common], match[common], strict=True):
            ax.plot([z[n].real, ref_z[k].real], [z[n].imag, ref_z[k].imag], "k-", lw=0.4, alpha=0.6)
        goals = [
            (ref_goal, REFERENCE, args.reference),
            (a * goal(args.out, suffix) + t, "k", suffix),
        ]
        for g, colour, label in goals:
            ax.scatter([g.real], [g.imag], marker="*", s=260, c=colour, edgecolors="k", zorder=5)
            ax.annotate(
                f"goal {label}", (g.real, g.imag), textcoords="offset points", xytext=(8, 8)
            )
        spawn = a * 0 + t
        ax.scatter([0, spawn.real], [0, spawn.imag], marker="s", s=70, c=[REFERENCE, "k"], zorder=5)
        frame(ax, f"{suffix} aligned on {args.reference}; lines every {LINK_FRAMES} frames")
        colours = [REFERENCE, *ROUTE_COLOURS[: len(set(b.route.tolist()))]]
        labels = [f"{args.reference} (reference)"] + [
            f"{suffix} route {r}" for r in sorted(set(b.route.tolist()))
        ]
        handles = [Line2D([], [], marker="o", ls="", c=c) for c in colours]
        handles += [
            Line2D([], [], marker="s", ls="", c="k"),
            Line2D([], [], marker="*", ls="", c="w", mec="k", ms=12),
        ]
        ax.legend(handles, [*labels, "spawn (reference grey, build black)", "goal"], fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out / f"overlay{name}.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 9))
        w = a * xy(b.walls) + t
        ax.scatter(ref.walls[:, 0], ref.walls[:, 1], s=0.3, c=REFERENCE, alpha=0.4, linewidths=0)
        ax.scatter(w.real, w.imag, s=0.3, c=BUILD, alpha=0.4, linewidths=0)
        frame(ax, f"map points {MIN_HEIGHT_M}-{MAX_HEIGHT_M} m above the floor, {suffix} aligned")
        ax.legend(
            [Line2D([], [], marker="o", ls="", c=c) for c in (REFERENCE, BUILD)],
            [args.reference, suffix],
        )
        fig.tight_layout()
        fig.savefig(args.out / f"walls{name}.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 9))
        shown = ax.scatter(
            ref_z.real[match],
            ref_z.imag[match],
            c=residual,
            s=2,
            cmap="viridis",
            vmin=0,
            vmax=vmax,
        )
        fig.colorbar(shown, ax=ax, label=f"residual to {suffix} (m; clipped at {vmax:.2f})")
        frame(ax, f"{args.reference} frames, residual to {suffix} aligned")
        fig.tight_layout()
        fig.savefig(args.out / f"residual{suffix}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
