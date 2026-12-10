"""
Maps the routes of a recording with ORB-SLAM3 RGB-D (depth from the images).

    uv run source/orbslam_nav/build_map.py --data data/eval/dev_like/10-c1
    uv run source/orbslam_nav/build_map.py --data <dir> --rebuild
    uv run source/orbslam_nav/build_map.py --data <dir> --no-global-ba
    uv run source/orbslam_nav/build_map.py --data <dir> --offline-loops
    uv run source/orbslam_nav/build_map.py --data <dir> --serial --suffix _s1

Maps every <data>/traj_* in order, a frame at a time once local mapping is idle, with
change_dataset() between routes. shutdown() writes the atlas to <data>/orb_atlas.osa; the
keyframes (Tcw, timestamp, map id; with the global BA, the default, also their Tcw before it,
``kf_tcw_before_ba``), the map points and the planar pose in the spawn frame of
every tracked frame (``frame_*``: the pose ORB-SLAM3's SaveTrajectory gives, the reference
keyframe's corrected pose composed with the relative one; ``frame_map`` is its map, only the
spawn keyframe's map shares the spawn frame) go to <data>/orb_map.npz, with the route lengths,
which tell the route and frame of a timestamp (see ``frame_of``). Both are kept until --rebuild.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import resource
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from geometry import CAMERA_HEIGHT
from orbslam_nav import config
from orbslam_nav.depth import depth_image
from orbslam_nav.frames import Spawn, origin

GLOBAL_BA_ITERATIONS = 20
"""Iterations of ``--global-ba``."""


def suffix() -> str:
    """The name of the cache variant (``$ORB_CACHE_SUFFIX``, empty by default, "_loops" for
    --offline-loops): every cache file of an atlas (orb_atlas, orb_map, orb_vlad) carries it."""
    return os.environ.get("ORB_CACHE_SUFFIX", "")


def atlas_path(data: Path) -> Path:
    """The atlas without its ".osa"."""
    return data / f"orb_atlas{suffix()}"


def map_path(data: Path) -> Path:
    return data / f"orb_map{suffix()}.npz"


def built(data: Path) -> bool:
    """Whether the atlas and the keyframes of ``data`` are there."""
    return map_path(data).exists() and atlas_path(data).with_suffix(".osa").exists()


def route_dirs(data: Path) -> list[Path]:
    return sorted(data.glob("traj_*"), key=lambda p: int(p.name.split("_")[1]))


def route_frames(route: Path) -> list[Path]:
    return sorted(route.glob("*.jpg"), key=lambda p: int(p.stem))


def frame_of(timestamps: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The route and the frame in it of each keyframe timestamp: the routes were fed back to
    back, config.DT apart."""
    index = np.rint(np.asarray(timestamps) / config.DT).astype(int)
    ends = np.cumsum(lengths)
    route = np.searchsorted(ends, index, side="right")
    return route, index - np.concatenate([[0], ends])[route]


def feed(
    slam, files: list[Path], clock: float, label: str, serial: bool = False
) -> tuple[list[str], float, int]:
    """The frames in order, each when local mapping is idle (``serial``: and loop closing has
    nothing pending and no global BA runs). The tracking states, the clock after the last frame
    and the frames fed without that."""
    wait = config.wait_serial if serial else config.wait_idle
    states, timeouts, started = [], 0, time.perf_counter()
    for i, f in enumerate(files, 1):
        timeouts += not wait(slam)
        image = cv2.imread(str(f))
        slam.track_rgbd(image, depth_image(image, CAMERA_HEIGHT), clock)
        clock += config.DT
        states.append(slam.tracking_state())
        if i % 500 == 0:
            print(
                f"[{label}] frame {i}/{len(files)} state={states[-1]} "
                f"maps={len(slam.list_maps())} elapsed={time.perf_counter() - started:.0f}s",
                file=sys.stderr,
                flush=True,
            )
    return states, clock, timeouts


def build(
    data: Path, global_ba: bool = True, offline_loops: bool = False, serial: bool = False
) -> None:
    routes = [route_frames(r) for r in route_dirs(data)]
    if not routes:
        raise SystemExit(f"{data}: no traj_* folders")
    started = time.perf_counter()
    states, timeouts, clock = [], 0, 0.0
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log.txt"
        with config.captured_log(log):
            slam = config.open_system(config.BUILD_FLAGS, save_to=atlas_path(data))
            for k, files in enumerate(routes):
                if k:
                    (config.wait_serial if serial else config.wait_idle)(slam)
                    slam.change_dataset()
                route_states, clock, late = feed(slam, files, clock, f"route {k}", serial)
                states += route_states
                timeouts += late
            time.sleep(2.0)  # a merge may still be running in the loop closing thread
            (config.wait_serial if serial else config.wait_idle)(slam)
            before = slam.get_all_keyframes()[2] if global_ba or offline_loops else None
            loops = None
            if offline_loops:
                from orbslam_nav.revisits import links, revisit_pairs, table

                graph = slam.get_graph()
                pairs = revisit_pairs(data, graph[0], graph[1])
                linked_before = links(slam, pairs)
                started_loops = time.perf_counter()
                loops = slam.offline_loop_closing(ba_iterations=GLOBAL_BA_ITERATIONS)
                loops_seconds = time.perf_counter() - started_loops
                linked_after = links(slam, pairs)
            if global_ba:
                started_ba = time.perf_counter()
                slam.global_ba(GLOBAL_BA_ITERATIONS)  # on the current map only
                print(f"global BA: {time.perf_counter() - started_ba:.0f} s", flush=True)
            mapped = time.perf_counter() - started
            maps = slam.list_maps()
            ids, stamps, tcw = slam.get_all_keyframes()
            point_maps, points = slam.get_all_map_points()
            frame_time, frame_map, frame_tcw = slam.get_trajectory()
            config.shutdown(slam)  # writes the atlas
        merges = len(re.findall("Merge finished!", log.read_text()))
    if not atlas_path(data).with_suffix(".osa").exists():
        raise SystemExit("the atlas was not written")
    spawn = Spawn(origin(stamps, tcw))
    np.savez(
        map_path(data),
        kf_map=ids,
        kf_time=stamps,
        kf_tcw=tcw,
        **({} if before is None else {"kf_tcw_before_ba": before}),
        **(
            {}
            if loops is None
            else {
                "loops_accepted": loops["accepted_pairs"],
                "revisit_a": pairs["a"],
                "revisit_b": pairs["b"],
                "revisit_route_a": pairs["route_a"],
                "revisit_route_b": pairs["route_b"],
                "revisit_linked_before": linked_before,
                "revisit_linked_after": linked_after,
            }
        ),
        point_map=point_maps,
        points=points,
        frame_time=frame_time,
        frame_map=frame_map,
        frame_pose=spawn.poses(frame_tcw),
        track_state=np.array(states),  # the tracking state after each fed frame, in feeding order
        lengths=np.array([len(f) for f in routes]),
        dt=config.DT,
    )
    first = next((i for i, s in enumerate(states) if s == "OK"), len(states))
    after = states[first:]
    lost = sum(s in ("LOST", "RECENTLY_LOST") for s in after) / max(len(after), 1)
    if loops is not None:
        counters = {k: v for k, v in loops.items() if not hasattr(v, "shape")}
        print(f"offline loops ({loops_seconds:.0f} s, with the global BA): {counters}")
        correction = loops["accepted_correction"]
        if len(correction):
            print(
                "  implied correction of the accepted loops (median, max): "
                f"{np.median(correction[:, 0]):.3f} / {correction[:, 0].max():.3f} m, "
                f"{np.median(correction[:, 1]):.2f} / {correction[:, 1].max():.2f} deg"
            )
        print(table("before", pairs, linked_before))
        print(table("after", pairs, linked_after))
    print(f"maps: {len(maps)} (id, keyframes, points): {[tuple(int(x) for x in m) for m in maps]}")
    print(f"merges: {merges}")
    print(f"lost: {lost:.1%} of {len(after)} frames after the first OK (frame {first})")
    print(
        f"states: {dict(collections.Counter(states))}; "
        f"frames fed without an idle mapper: {timeouts}"
    )
    print(
        f"time: mapping {mapped:.0f} s for {len(states)} frames, "
        f"shutdown and save {time.perf_counter() - started - mapped:.0f} s"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True, help="a recording with traj_* folders")
    p.add_argument("--rebuild", action="store_true", help="map again, over the cache")
    p.add_argument(
        "--global-ba",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="a global bundle adjustment of the final map before saving (default on; "
        "--offline-loops does its own)",
    )
    p.add_argument(
        "--offline-loops",
        action="store_true",
        help="offline loop closing of the final map (loop edges, essential graph, point fusion, "
        "global BA) before saving, instead of the global BA; the caches are "
        "orb_atlas_loops.osa, orb_map_loops.npz",
    )
    p.add_argument(
        "--serial",
        action="store_true",
        help="feed a frame only when local mapping is idle, loop closing has nothing pending "
        "and no global BA is running (the mapping thread cannot run ahead of the others)",
    )
    p.add_argument(
        "--suffix",
        default=None,
        help="the cache variant's name (orb_atlas<suffix>.osa, ...), over the options' own",
    )
    args = p.parse_args()
    if args.offline_loops:
        args.global_ba = False  # the offline loop closing ends with its own global BA
        os.environ["ORB_CACHE_SUFFIX"] = "_loops"
    if args.suffix is not None:
        os.environ["ORB_CACHE_SUFFIX"] = args.suffix
    if not args.rebuild and built(args.data):
        print(f"{map_path(args.data)} exists: --rebuild to redo")
        return
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # an abort must not wedge apport
    build(args.data, args.global_ba, args.offline_loops, args.serial)


if __name__ == "__main__":
    main()
