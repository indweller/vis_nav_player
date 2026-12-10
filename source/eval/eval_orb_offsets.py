"""
Does the ORB-SLAM3 map put the same place at the same place, route to route?

    uv run source/eval/eval_orb_offsets.py
    ORB_CACHE_SUFFIX=_s1 uv run source/eval/eval_orb_offsets.py --data data/eval/7

For the keyframe pairs from different routes within PAIR_M and PAIR_DEG of each other in truth
(poses.json), the distance (m) and the yaw difference (degrees) the map puts between them, planar
poses in the spawn frame, as percentiles per route pair; and the keyframes' ATE as eval_orb_map.py
(SE(3), no scale fit). ORB_CACHE_SUFFIX picks the atlas variant (build_map.py --suffix).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from eval_orb_map import DEFAULT, rigid, truth_of
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.frames import Spawn, origin
from scipy.spatial import cKDTree

PAIR_M, PAIR_DEG = 0.1, 15.0
PERCENTILES = (50, 90, 99, 100)


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path(DEFAULT))
    p.add_argument(
        "--poses",
        default="kf_tcw",
        help="the keyframe poses of orb_map.npz: kf_tcw_before_ba is the --global-ba build's, "
        "before the adjustment",
    )
    args = p.parse_args()
    with np.load(map_path(args.data)) as saved:
        kf_map, kf_time, kf_tcw, lengths = (
            saved[k] for k in ("kf_map", "kf_time", args.poses, "lengths")
        )
    truth = truth_of(args.data)
    route, frame = frame_of(kf_time, lengths)
    world = np.array([truth[r][f] for r, f in zip(route, frame, strict=True)])
    planar = Spawn(origin(kf_time, kf_tcw)).poses(kf_tcw)
    main_map = kf_map[int(np.argmin(kf_time))]
    keep = np.where(kf_map == main_map)[0]
    print(f"{map_path(args.data)}: {len(kf_map)} keyframes, maps {sorted(set(kf_map.tolist()))}")

    centres = -np.einsum("nji,nj->ni", kf_tcw[:, :3, :3], kf_tcw[:, :3, 3])
    gt = np.column_stack([world[keep, :2], np.zeros(len(keep))])
    r, t = rigid(centres[keep], gt)
    ate = np.linalg.norm(gt - (centres[keep] @ r.T + t), axis=1)
    print(
        f"keyframe ATE (SE(3), no scale, main map, {len(keep)} keyframes): "
        f"rmse {np.sqrt((ate**2).mean()):.3f}  median {np.median(ate):.3f}  max {ate.max():.3f} m"
    )

    tree = cKDTree(world[keep, :2])
    pairs = tree.query_pairs(PAIR_M, output_type="ndarray")
    a, b = keep[pairs[:, 0]], keep[pairs[:, 1]]
    yaw_gap = np.abs(wrap_deg(np.degrees(world[a, 2] - world[b, 2])))
    ok = (route[a] != route[b]) & (yaw_gap <= PAIR_DEG)
    a, b = a[ok], b[ok]
    metres = np.hypot(*(planar[a, :2] - planar[b, :2]).T)
    degrees = np.abs(wrap_deg(np.degrees(planar[a, 2] - planar[b, 2])))
    truth_m = np.hypot(*(world[a, :2] - world[b, :2]).T)
    truth_deg = np.abs(wrap_deg(np.degrees(world[a, 2] - world[b, 2])))
    print(
        f"\nkeyframe pairs of different routes within {PAIR_M} m and {PAIR_DEG:.0f} deg in truth: "
        f"{len(a)}\n  {'route pair':<12}{'n':>6}   map distance m "
        f"{'p50':>6}{'p90':>7}{'p99':>7}{'max':>7}   map yaw deg "
        f"{'p50':>6}{'p90':>7}{'p99':>7}{'max':>7}"
    )
    pair = np.array(
        [min(route[x], route[y]) * 10 + max(route[x], route[y]) for x, y in zip(a, b, strict=True)]
    )
    for label, mask in [("all", np.ones(len(a), bool))] + [
        (f"{k // 10}-{k % 10}", pair == k) for k in sorted(set(pair.tolist()))
    ]:
        if not mask.any():
            continue
        d = np.percentile(metres[mask], PERCENTILES)
        y = np.percentile(degrees[mask], PERCENTILES)
        print(
            f"  {label:<12}{mask.sum():>6}   "
            + " " * 16
            + "".join(f"{v:>7.3f}" for v in d)
            + " " * 16
            + "".join(f"{v:>7.2f}" for v in y)
        )
    print(
        f"  (truth: distance median {np.median(truth_m):.3f} m, yaw median "
        f"{np.median(truth_deg):.1f} deg)"
    )


if __name__ == "__main__":
    main()
