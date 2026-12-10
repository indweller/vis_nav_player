"""
Keyframe error of the ORB-SLAM3 maps (orbslam_nav/build_map.py) against a recording's ground truth.

    uv run source/eval/eval_orb_map.py
    uv run source/eval/eval_orb_map.py --data data/eval/7

Per map: the keyframes' camera centres fitted to their true positions (poses.json at the
keyframe's frame) by one rigid transform, SE(3) with no scale (true z = 0): the RMSE, median and
max error in metres. Then, per map, the planar poses in the spawn frame (frames.Spawn) against
the truth moved into it, without any fit: position (m) and yaw (degrees) error, median and max.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.frames import Spawn, origin

DEFAULT = "data/eval/dev_like/10-c1"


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


def rigid(est: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch: R, t with gt ~ est @ R.T + t."""
    ce, cg = est.mean(0), gt.mean(0)
    u, _, vt = np.linalg.svd((est - ce).T @ (gt - cg))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, cg - r @ ce


def stats(error: np.ndarray) -> str:
    rmse = np.sqrt((error**2).mean())
    return f"rmse {rmse:.3f}  median {np.median(error):.3f}  max {error.max():.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path(DEFAULT))
    args = p.parse_args()
    if not map_path(args.data).exists():
        raise SystemExit(f"{map_path(args.data)} is missing: run orbslam_nav/build_map.py")
    with np.load(map_path(args.data)) as saved:
        kf_map, kf_time, kf_tcw, lengths = (
            saved[k] for k in ("kf_map", "kf_time", "kf_tcw", "lengths")
        )
    truth = truth_of(args.data)
    route, frame = frame_of(kf_time, lengths)
    world = np.array([truth[r][f] for r, f in zip(route, frame, strict=True)])
    spawn = Spawn(origin(kf_time, kf_tcw))
    first = int(np.argmin(kf_time))
    planar = spawn.poses(kf_tcw)
    expected = to_spawn(world, world[first])
    centres = -np.einsum("nji,nj->ni", kf_tcw[:, :3, :3], kf_tcw[:, :3, 3])  # -R^T t
    print(f"{args.data}: {len(kf_map)} keyframes, {len(set(kf_map.tolist()))} maps")
    for m in sorted(set(kf_map.tolist())):
        sel = np.where(kf_map == m)[0]
        routes = sorted(set(route[sel].tolist()))
        if len(sel) < 4:
            print(f"map {m}: {len(sel)} keyframes, routes {routes}: too few")
            continue
        gt = np.column_stack([world[sel, :2], np.zeros(len(sel))])
        r, t = rigid(centres[sel], gt)
        ate = np.linalg.norm(gt - (centres[sel] @ r.T + t), axis=1)
        print(f"map {m}: {len(sel)} keyframes, routes {routes}\n  ATE (SE(3), m): {stats(ate)}")
        position = np.hypot(*(planar[sel, :2] - expected[sel, :2]).T)
        yaw = np.degrees(
            np.abs((planar[sel, 2] - expected[sel, 2] + math.pi) % (2 * math.pi) - math.pi)
        )
        print(f"  spawn frame, no fit: position (m) {stats(position)}")
        print(f"                       yaw (deg) {stats(yaw)}")


if __name__ == "__main__":
    main()
