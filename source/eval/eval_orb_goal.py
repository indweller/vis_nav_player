"""
Goal localisation by ORB-SLAM3 (orbslam_nav/goal.py) against the truth.

    uv run source/eval/eval_orb_goal.py
    uv run source/eval/eval_orb_goal.py --method reloc --goals 4

On dev_like/10-c1 (needing its atlas, orbslam_nav/build_map.py): the four photos of
<data>/target.jpg, and the photos of eval_orb_agent's goals (goal 0 the simulator's targets();
the others random poses, rendered at the photos' camera height, JPEG-encoded as the server
does), each localised and compared with the true goal moved into the spawn frame (the true pose
of route 0's first keyframe). Prints the chosen view, its inliers, how many views agree and the
position (m) and yaw (degrees) error; success is within 0.2 m and 20 degrees.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from eval_orb_agent import dev_goals, spawn_truth
from eval_orb_map import to_spawn, truth_of
from geometry import between, compose, wrap
from orbslam_nav.build_map import built, frame_of, map_path
from orbslam_nav.goal import METHODS, Goal, find_goal

SUCCESS_M, SUCCESS_DEG = 0.2, 20.0


def mapped_truth(data: Path, world_pose: np.ndarray) -> np.ndarray:
    """The true world pose ``world_pose`` in the map's own frame, by the tracked frame nearest to
    it: its true pose and its map pose give the pose in the map near there, whatever the drift
    of the map's spawn frame."""
    with np.load(map_path(data)) as saved:
        keep = saved["frame_map"] == saved["kf_map"][int(np.argmin(saved["kf_time"]))]
        route, index = frame_of(saved["frame_time"][keep], saved["lengths"])
        poses = saved["frame_pose"][keep]
    truth_by_route = truth_of(data)
    truth = np.array([truth_by_route[r][i] for r, i in zip(route, index, strict=True)])
    n = int(np.argmin(np.hypot(*(truth[:, :2] - world_pose[:2]).T)))
    return np.array(compose(tuple(poses[n]), between(tuple(truth[n]), tuple(world_pose))))


def report(label: str, found: Goal | None, true: np.ndarray, local: np.ndarray) -> bool | None:
    """Prints the row of a goal found against the true pose in the spawn frame (``true``: the
    success test) and in the map near the goal (``local``); whether the goal is within the
    success bounds (None: no goal)."""
    if found is None:
        print(f"{label}: no view placed")
        return None
    error = math.hypot(found.x - true[0], found.y - true[1])
    yaw = abs(math.degrees(wrap(found.yaw - true[2])))
    near = math.hypot(found.x - local[0], found.y - local[1])
    near_yaw = abs(math.degrees(wrap(found.yaw - local[2])))
    ok = error <= SUCCESS_M and yaw <= SUCCESS_DEG
    views = " ".join(
        f"[{v.k}: {'-' if v.pose is None else f'{v.inliers} in'}{' agrees' if v.agrees else ''}]"
        for v in found.views
    )
    print(
        f"{label}: view {found.k} ({found.inliers} inliers), "
        f"{sum(v.agrees for v in found.views)}/4 agree {views}, group {list(found.group)} "
        f"({found.source})\n"
        f"  spawn frame: {error:.3f} m, {yaw:.1f} deg: {'ok' if ok else 'FAIL'}; "
        f"map near the goal: {near:.3f} m, {near_yaw:.1f} deg",
        flush=True,
    )
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/eval/dev_like/10-c1"))
    p.add_argument("--goals", type=int, default=10, help="goals, the simulator's included")
    p.add_argument("--method", choices=METHODS, default="frames")
    args = p.parse_args()
    if not built(args.data):
        raise SystemExit(f"{args.data} has no atlas: run orbslam_nav/build_map.py")
    seed, world, goals = dev_goals(args.data, args.goals)
    spawn = spawn_truth(args.data)
    results = []
    sheet = cv2.imread(str(args.data / "target.jpg"))
    pose = np.array(goals[0].pose)
    results.append(
        report(
            "target.jpg",
            find_goal(args.data, np.split(sheet, 4, axis=1), args.method),
            to_spawn(pose[None], spawn)[0],
            mapped_truth(args.data, pose),
        )
    )
    for goal in goals:
        photos = [
            cv2.imdecode(np.frombuffer(world.jpeg(p), np.uint8), cv2.IMREAD_COLOR)
            for p in goal.photos
        ]
        pose = np.array(goal.pose)
        found = find_goal(args.data, photos, args.method)
        results.append(
            report(
                f"goal {goal.id} ({goal.bucket})",
                found,
                to_spawn(pose[None], spawn)[0],
                mapped_truth(args.data, pose),
            )
        )
    ok = sum(r is True for r in results)
    print(f"{args.method}: within {SUCCESS_M} m and {SUCCESS_DEG:.0f} deg: {ok}/{len(results)}")


if __name__ == "__main__":
    main()
