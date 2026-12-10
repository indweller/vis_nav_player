"""
A constrained global bundle adjustment of an ORB-SLAM3 atlas: a post-pass, the atlas is not mapped
again.

    uv run source/orbslam_nav/constrained_ba.py --data data/eval/dev_like/10-c1
    ORB_CACHE_SUFFIX=_c1 uv run source/orbslam_nav/constrained_ba.py --data data/8869523a7415
    uv run source/orbslam_nav/constrained_ba.py --data <dir> --priors heading --out-suffix _cba_h

Loads ``orb_atlas<suffix>.osa`` (suffix: ``$ORB_CACHE_SUFFIX``, as build_map.py), optimises the
spawn map (the one of the earliest keyframe) with ``System.constrained_global_ba`` and writes
``orb_atlas<out>.osa`` and ``orb_map<out>.npz`` (out: ``<suffix>_cba``, or ``--out-suffix``) and the
costs to ``orb_cba<out>.json``. All keyframes and points are free; the reprojection edges are
the usual ones, and each of the priors that ``--priors`` names adds:

  planarity  per keyframe: the camera's height (the map's median) and its pitch and roll (zero),
             against the map's vertical axis (the mean down vector of the cameras);
  heading    per keyframe in a FORWARD run (``forward_runs``): its yaw to the nearest axis of the
             map's axis frame (offset: the circular mean of 4 yaw over those keyframes, / 4),
             Huber kernel;
  odometry   between time-consecutive keyframes of a route: the summed per-tick motion
             (``motion.json``) of the recorded actions between them; the variance is the sum of
             the ticks' (``std`` of motion.json), so the information falls with the tick count.

``orb_map<out>.npz`` has the keys of build_map.py's, with the keyframes' and points' new poses
(``kf_tcw_before_cba`` the old keyframe poses). ``frame_pose`` is not recomputed (the tracking
history is not in an atlas): each frame of the spawn map moves with the planar correction of the
keyframe nearest to it in its route.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
from pathlib import Path

import numpy as np
from geometry import between, compose
from orbslam_nav import config
from orbslam_nav.build_map import atlas_path, frame_of, map_path, route_dirs
from orbslam_nav.frames import Spawn, origin

PRIORS = ("planarity", "heading", "odometry")
NEIGHBOURS = 3
"""A keyframe is in a FORWARD run when its frame and this many on each side are FORWARD."""
SIGMA_FLOOR = (0.005, 0.005, 0.005)
"""Least standard deviation (m, m, rad) of an odometry edge: some actions have none in a part."""
MOVES = ("FORWARD", "BACKWARD", "LEFT", "RIGHT")


def forward_runs(data: Path, routes: int) -> list[np.ndarray]:
    """Per route, the frames that are FORWARD with NEIGHBOURS FORWARD frames each side."""
    out = []
    for r in range(routes):
        records = json.loads((data / f"traj_{r}" / "data_info.json").read_text())
        forward = np.array([x["action"] == ["FORWARD"] for x in records])
        inside = forward.copy()
        for k in range(1, NEIGHBOURS + 1):
            inside[k:] &= forward[:-k]
            inside[:-k] &= forward[k:]
        inside[:NEIGHBOURS] = False
        inside[-NEIGHBOURS:] = False
        out.append(inside)
    return out


def odometry_edges(
    data: Path, route: np.ndarray, frame: np.ndarray, time: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Edges between the keyframes (``route``, ``frame``, ``time``: of the spawn map) that are
    consecutive in time on one route: ``(from, to, z, sigma)``, the timestamps, the planar pose
    (ahead, left, yaw) of ``to`` in the frame of ``from`` from the recorded actions of the frames
    after ``from`` up to ``to`` (IDLE: no motion) and its standard deviations.
    An edge over any other action is left out."""
    motion = json.loads((data / "motion.json").read_text())
    actions = [
        [
            r["action"][0] if len(r["action"]) == 1 else None
            for r in json.loads((d / "data_info.json").read_text())
        ]
        for d in route_dirs(data)
    ]
    order = np.lexsort((frame, route))
    sel = []
    for a, b in zip(order[:-1], order[1:], strict=True):
        if route[a] != route[b] or frame[a] == frame[b]:
            continue
        pose, variance, known = (0.0, 0.0, 0.0), np.zeros(3), True
        for action in actions[route[a]][frame[a] + 1 : frame[b] + 1]:
            if action == "IDLE":
                continue
            if action not in MOVES:
                known = False
                break
            step = motion[action]
            pose = compose(pose, (step["dx"], step["dy"], step["dyaw"]))
            variance += np.square(step["std"])
        if known:
            sigma = np.maximum(np.sqrt(variance), SIGMA_FLOOR)
            sel.append((time[a], time[b], pose, sigma))
    if not sel:
        return (np.empty(0), np.empty(0), np.empty((0, 3)), np.empty((0, 3)))
    return (
        np.array([s[0] for s in sel]),
        np.array([s[1] for s in sel]),
        np.array([s[2] for s in sel]),
        np.array([s[3] for s in sel]),
    )


def build_priors(data: Path, saved, names, sigmas: dict) -> dict:
    """The ``priors`` of ``constrained_global_ba``, from the map ``saved`` (orb_map.npz)."""
    kf_map, kf_time, lengths = saved["kf_map"], saved["kf_time"], saved["lengths"]
    spawn = kf_map == kf_map[int(np.argmin(kf_time))]
    time = kf_time[spawn]
    route, frame = frame_of(time, lengths)
    priors = {}
    if "planarity" in names:
        priors["planarity"] = {
            "height": sigmas["height"],
            "pitch": math.radians(sigmas["pitch"]),
            "roll": math.radians(sigmas["roll"]),
        }
    if "heading" in names:
        runs = forward_runs(data, len(lengths))
        use = np.array(
            [0 <= f < len(runs[r]) and runs[r][f] for r, f in zip(route, frame, strict=True)]
        )
        priors["heading"] = {"sigma": math.radians(sigmas["heading"]), "times": time[use]}
    if "odometry" in names:
        a, b, z, sigma = odometry_edges(data, route, frame, time)
        priors["odometry"] = {"from": a, "to": b, "z": z, "sigma": sigma}
    return priors


def with_corrected_frames(saved: dict, old_tcw: np.ndarray, new_tcw: np.ndarray) -> np.ndarray:
    """``frame_pose`` of ``saved`` (planar, spawn frame) with each spawn-map frame moved by the
    correction (new pose after old) of the keyframe nearest to it in its route."""
    kf_time, kf_map, lengths = saved["kf_time"], saved["kf_map"], saved["lengths"]
    spawn = kf_map == kf_map[int(np.argmin(kf_time))]
    old = Spawn(origin(kf_time, old_tcw)).poses(old_tcw)
    new = Spawn(origin(kf_time, new_tcw)).poses(new_tcw)
    route, frame = frame_of(kf_time, lengths)
    f_route, f_frame = frame_of(saved["frame_time"], lengths)
    out = saved["frame_pose"].copy()
    for r in range(len(lengths)):
        mine = np.where(spawn & (route == r))[0]
        frames = np.where((saved["frame_map"] == kf_map[int(np.argmin(kf_time))]) & (f_route == r))[
            0
        ]
        if not len(mine) or not len(frames):
            continue
        at = frame[mine]
        for i in frames:
            k = mine[int(np.argmin(np.abs(at - f_frame[i])))]
            delta = compose(tuple(new[k]), between(tuple(old[k]), tuple(out[i])))
            out[i] = delta
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--priors", nargs="*", choices=PRIORS, default=list(PRIORS), help="the priors to add"
    )
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--sigma-height", type=float, default=0.01, help="m")
    p.add_argument("--sigma-pitch", type=float, default=1.0, help="degrees")
    p.add_argument("--sigma-roll", type=float, default=1.0, help="degrees")
    p.add_argument("--sigma-heading", type=float, default=2.0, help="degrees")
    p.add_argument("--out-suffix", default=None, help="default: the input suffix + _cba")
    args = p.parse_args()
    source = os.environ.get("ORB_CACHE_SUFFIX", "")
    out = args.out_suffix if args.out_suffix is not None else f"{source}_cba"
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with np.load(map_path(args.data)) as f:
        saved = {k: f[k] for k in f.files}
    sigmas = {
        "height": args.sigma_height,
        "pitch": args.sigma_pitch,
        "roll": args.sigma_roll,
        "heading": args.sigma_heading,
    }
    priors = build_priors(args.data, saved, args.priors, sigmas)
    slam = config.open_system({"System.KeepLoadedMapActive": 1}, load_atlas=atlas_path(args.data))
    config.wait_idle(slam)
    report = slam.constrained_global_ba(priors, args.iterations)
    config.wait_idle(slam)
    ids, stamps, tcw = slam.get_all_keyframes()
    point_maps, points = slam.get_all_map_points()
    os.environ["ORB_CACHE_SUFFIX"] = out
    slam.save_atlas(str(atlas_path(args.data).resolve()))
    config.shutdown(slam)
    before = dict(zip(saved["kf_time"].tolist(), saved["kf_tcw"], strict=True))
    old_tcw = np.array([before[t] for t in stamps.tolist()])
    saved["frame_pose"] = with_corrected_frames(
        {**saved, "kf_time": stamps, "kf_map": ids}, old_tcw, tcw
    )
    saved.update(kf_map=ids, kf_time=stamps, kf_tcw=tcw, kf_tcw_before_cba=old_tcw)
    saved.update(point_map=point_maps, points=points)
    np.savez(map_path(args.data), **saved)
    report["priors"] = args.priors
    report["sigmas"] = sigmas
    report["iterations_requested"] = args.iterations
    atlas_path(args.data).with_name(f"orb_cba{out}.json").write_text(json.dumps(report, indent=1))
    for name in ("reprojection", "planarity", "heading", "odometry"):
        b, a = report["before"][name], report["after"][name]
        if b["count"]:
            print(
                f"{name:<13}{b['count']:>8} edges  robust {b['robust']:>13.1f} -> "
                f"{a['robust']:>13.1f}  chi2 {b['chi2']:>13.4g} -> {a['chi2']:>13.4g}  "
                f"median {b['median']:.2f} -> {a['median']:.2f}"
            )
    print(f"reprojection edges behind the camera: {report['before']['reprojection']['behind']}")
    print(
        f"vertical {np.round(report['down'], 4)}, height {report['height']:.4f} m, axis offset "
        f"{math.degrees(report['heading_offset']):.2f} deg, iterations {report['iterations']}"
    )
    print(f"wrote {atlas_path(args.data).with_suffix('.osa')}, {map_path(args.data)}")


if __name__ == "__main__":
    main()
