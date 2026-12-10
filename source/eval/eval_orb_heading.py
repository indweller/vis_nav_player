"""
A truth-free heading score of ORB-SLAM3 atlases: how well the keyframes' yaw lies on an axis.

    uv run source/eval/eval_orb_heading.py --data data/fa948e96c322 --suffix "" _a1 _a1_cba

The keyframes of the spawn map (orbslam_nav.frames, the spawn frame) in a FORWARD run: the frame and
its NEIGHBOURS neighbours on each side are FORWARD in traj_*/data_info.json (not turning
there). The axis offset is refitted from those keyframes, the circular mean of their yaw modulo 90
degrees; the deviation of a keyframe is |wrap90(yaw - offset)|, the angle to the nearest axis. Per
suffix: the offset and the keyframes counted, then ``n:median/p90`` (degrees) overall, per third of
the map by frame index (the recording's frames, all routes in a row) and per route.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.constrained_ba import forward_runs
from orbslam_nav.frames import Spawn, origin


def deviation(yaw: np.ndarray, offset: float) -> np.ndarray:
    """Radians: the angle from ``yaw`` to the nearest axis (``offset`` + a multiple of 90 deg)."""
    return np.abs((yaw - offset + math.pi / 4) % (math.pi / 2) - math.pi / 4)


def stats(d: np.ndarray) -> str:
    return f"{len(d)}:{np.median(d):.1f}/{np.percentile(d, 90):.1f}" if len(d) else "0:-"


def score(data: Path) -> str:
    """The report line of the atlas variant ``$ORB_CACHE_SUFFIX`` of ``data``."""
    with np.load(map_path(data)) as saved:
        time, tcw, kf_map, lengths, dt = (
            saved[k] for k in ("kf_time", "kf_tcw", "kf_map", "lengths", "dt")
        )
    spawn = kf_map == kf_map[int(np.argmin(time))]
    time, tcw = time[spawn], tcw[spawn]
    yaw = Spawn(origin(time, tcw)).poses(tcw)[:, 2]
    route, frame = frame_of(time, lengths)
    runs = forward_runs(data, len(lengths))
    use = np.array(
        [0 <= f < len(runs[r]) and runs[r][f] for r, f in zip(route, frame, strict=True)]
    )
    offset = np.angle(np.exp(4j * yaw[use]).mean()) / 4
    d = np.degrees(deviation(yaw, offset))
    index = np.rint(time / float(dt)).astype(int)
    edges = np.linspace(index.min(), index.max() + 1, 4)
    thirds = "  ".join(
        stats(d[use & (index >= a) & (index < b)])
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    )
    routes = "  ".join(f"r{r}={stats(d[use & (route == r)])}" for r in range(len(lengths)))
    return (
        f"axis {math.degrees(offset):6.1f} deg  keyframes {use.sum()}/{len(use)}  overall "
        f"{stats(d[use])} | thirds {thirds} | {routes}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/eval/dev_like/10-c1"))
    p.add_argument("--suffix", nargs="+", default=[""], help="atlas variants (ORB_CACHE_SUFFIX)")
    args = p.parse_args()
    print("n:median/p90 of the deviation from the nearest axis, degrees")
    for suffix in args.suffix:
        os.environ["ORB_CACHE_SUFFIX"] = suffix
        print(f"{suffix or '(default)':<14}{score(args.data)}")


if __name__ == "__main__":
    main()
