"""
A truth-free check of an ORB-SLAM3 atlas against the map agent's map (map_graph.npz).

    uv run source/eval/eval_orb_frame_fit.py --data data/fa948e96c322 --suffix _a1 _a2 _a3

The map agent's pose of every frame (``poses_<route>`` of map_graph.npz) and the planar pose of
every ORB keyframe of the atlas's main map (orbslam_nav.frames, the spawn frame) at the same frames:
one similarity of the floor plane (scale, rotation, translation: Sim(3) restricted to the floor, as
both maps are level) takes the ORB positions to the map agent's. Fitted by least squares, then
again to the best FIT_KEEP of the residuals (a few keyframes of a wrong merge must not tilt it);
the residual (m) of every keyframe is then reported: median, p90, max.

``fit`` and ``Fit.to_map_agent`` are for the other scripts: the ORB goal in the map agent's frame.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from geometry import wrap
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.frames import Spawn, origin

FIT_KEEP = 0.8


class Fit(NamedTuple):
    scale: float
    theta: float
    t: complex
    residual: np.ndarray
    """Metres, per keyframe of the main map."""
    keyframes: int
    maps: int

    def to_map_agent(self, pose) -> tuple[float, float, float]:
        """An ORB planar pose ``(x, y, yaw)`` in the map agent's frame."""
        z = self.scale * np.exp(1j * self.theta) * complex(pose[0], pose[1]) + self.t
        return float(z.real), float(z.imag), float(wrap(pose[2] + self.theta))


def similarity(z: np.ndarray, w: np.ndarray) -> tuple[complex, complex]:
    """``a, b`` minimising |a z + b - w|^2 (a complex: scale and rotation)."""
    zc, wc = z.mean(), w.mean()
    a = (np.conj(z - zc) * (w - wc)).sum() / (np.abs(z - zc) ** 2).sum()
    return a, wc - a * zc


def fit(data: Path) -> Fit:
    with np.load(map_path(data)) as saved:
        kf_map, kf_time, kf_tcw, lengths = (
            saved[k] for k in ("kf_map", "kf_time", "kf_tcw", "lengths")
        )
    with np.load(data / "map_graph.npz") as graph:
        poses = [graph[f"poses_{k}"] for k in range(len(lengths))]
    route, frame = frame_of(kf_time, lengths)
    keep = np.where(kf_map == kf_map[int(np.argmin(kf_time))])[0]
    planar = Spawn(origin(kf_time, kf_tcw)).poses(kf_tcw)[keep]
    target = np.array([poses[r][f][:2] for r, f in zip(route[keep], frame[keep], strict=True)])
    z, w = planar[:, 0] + 1j * planar[:, 1], target[:, 0] + 1j * target[:, 1]
    a, b = similarity(z, w)
    inner = np.argsort(np.abs(a * z + b - w))[: int(FIT_KEEP * len(z))]
    a, b = similarity(z[inner], w[inner])
    return Fit(
        float(abs(a)),
        float(np.angle(a)),
        b,
        np.abs(a * z + b - w),
        len(keep),
        len(set(kf_map.tolist())),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/fa948e96c322"))
    p.add_argument("--suffix", nargs="+", default=[""], help="atlas variants (ORB_CACHE_SUFFIX)")
    args = p.parse_args()
    print(f"{'suffix':<10}{'keyframes':>10}{'maps':>6}{'scale':>8}{'rot deg':>9}", end="")
    print("   residual m: median     p90     max")
    for suffix in args.suffix:
        os.environ["ORB_CACHE_SUFFIX"] = suffix
        f = fit(args.data)
        r = f.residual
        print(
            f"{suffix or '(default)':<10}{f.keyframes:>10}{f.maps:>6}{f.scale:>8.3f}"
            f"{math.degrees(f.theta):>9.1f}",
            end="",
        )
        print(f"{'':>13}{np.median(r):>7.3f}{np.percentile(r, 90):>8.3f}{r.max():>8.3f}")


if __name__ == "__main__":
    main()
