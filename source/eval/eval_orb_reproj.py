"""
Does the reprojection consistency of an ORB-SLAM3 atlas tell a good build from a bad one?

    uv run source/eval/eval_orb_reproj.py --data data/8869523a7415 --suffix _c1 _c2 _c6

Per atlas variant, on the spawn map (the one of the earliest keyframe): the median squared whitened
reprojection error over all its observations (a map point seen in a keyframe; stereo: 3 residuals,
mono: 2, as the bundle adjustment's) and the number of observations whose point is behind the
keyframe's camera, from the loaded atlas (``System.consistency``), beside the map's accuracy:
the keyframes' ATE (SE(3), as eval_orb_map.py) where the recording has poses.json, otherwise the
fit residual to map_graph.npz (eval_orb_frame_fit.py): median / p90 / max, metres.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from eval_orb_cba import error
from orbslam_nav import config
from orbslam_nav.build_map import atlas_path, map_path


def score(data: Path) -> tuple[int, int, int, float, int]:
    """``(keyframes, points, observations, median, behind)`` of the spawn map of the atlas
    ``$ORB_CACHE_SUFFIX`` of ``data``."""
    with np.load(map_path(data)) as saved:
        spawn = int(saved["kf_map"][int(np.argmin(saved["kf_time"]))])
    slam = config.open_system({"System.KeepLoadedMapActive": 1}, load_atlas=atlas_path(data))
    maps = slam.consistency()
    config.shutdown(slam)
    (_, keyframes, points, edges, behind, median) = next(m for m in maps if m[0] == spawn)
    return keyframes, points, edges, median, behind


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--suffix", nargs="+", default=[""], help="atlas variants (ORB_CACHE_SUFFIX)")
    args = p.parse_args()
    for suffix in args.suffix:
        os.environ["ORB_CACHE_SUFFIX"] = suffix
        keyframes, points, edges, median, behind = score(args.data)
        label, e = error(args.data)
        print(
            f"{args.data.name:<14}{suffix or '(plain)':<10}kfs {keyframes:>5} points {points:>7} "
            f"observations {edges:>8}  median chi2 {median:>9.2f}  behind {behind:>6} "
            f"({behind / max(edges, 1):6.2%})  {label} median {np.median(e):.3f} "
            f"p90 {np.percentile(e, 90):.3f} max {e.max():.3f} m",
            flush=True,
        )


if __name__ == "__main__":
    main()
