"""
``map_agent.MapAgent``'s navigation (planner, navigator, controller, homing, wall guard, stall
recovery) on the offline COLMAP model (colmap_map.ColmapMap) in place of the frozen map. Nothing in
map_agent.py changes.

  - planner: PlaceGraph over the model's registered stride images (every one a node), the walls
    from the model's 3D points; an extra link needs LINK_POINTS 3D points seen by both images (in
    place of the SIFT inlier count of the frozen map's links);
  - localiser: ``localiser.Localiser`` with its fix from ``ColmapMap.fix`` (PnP on the model's 3D
    points); the prediction, gating (jump gate, two-fix confirmation, sigma blending), lost
    behaviour and online motion are the base class's, and the layout check passes with the PnP;
  - goal: each of the four photos placed by PnP with all images as candidates; view k's heading
    less 90 * k degrees is the goal's, and the largest set of views agreeing within AGREE_M and
    AGREE_DEG gives it, the mean weighted by inliers; None when no two views agree.

    uv run source/colmap_nav/colmap_map_agent.py --challenge <id>
    uv run source/colmap_nav/colmap_map_agent.py --test-local --data data/<id>

The model comes from build_model.py --mapper global, then manhattan_mapper.py --input global
--point-bound. The run is logged like map_agent's, to data/logs/colmap/<challenge>/<timestamp>/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import caches
import cli
import mapping
import numpy as np
from colmap_nav.colmap_map import MODEL, ColmapMap
from frozen_map import SiftStore
from geometry import CAMERA, Camera, FloorMask, Pose, compose, wrap
from localiser import FIX_RADIUS_M, Localiser
from map_agent import (
    FLOOR_MASK_PATH,
    MOTION_NAME,
    SERVO_MIN_MATCHES,
    Config,
    MapAgent,
    RunLog,
    add_config_arguments,
    config_from,
    goal_views,
    local_data_dir,
    planner_options,
    pose_text,
)
from mapping import HORIZON_SHIFT_PX
from navigator import Navigator
from paths import ROOT
from planner import PlaceGraph
from servo import Servo
from vis_nav_sdk import run

LINK_POINTS = 15
"""3D points two images must share for a link the route did not drive."""
AGREE_M, AGREE_DEG = 0.15, 10.0
"""Two views' goals agree within this position and yaw."""
START_TRIES = 3
"""Local fix attempts that must all fail before the start is fixed over all images."""


class Goal(NamedTuple):
    x: float
    y: float
    yaw: float
    """The goal's pose: the inlier-weighted mean of the views in ``group``."""
    views: list[tuple[Pose, int] | None]
    """Per photo, the goal its view gives (the view's heading less 90 * k degrees) and the
    inliers; None where the photo was not placed."""
    group: tuple[int, ...]


def agree(a: Pose, b: Pose) -> bool:
    return (
        math.hypot(a[0] - b[0], a[1] - b[1]) <= AGREE_M
        and abs(math.degrees(wrap(a[2] - b[2]))) <= AGREE_DEG
    )


def find_goal(colmap: ColmapMap, photos: list[np.ndarray]) -> Goal | None:
    """The goal from its four BGR ``photos`` (see the module doc)."""
    views = []
    for k, photo in enumerate(photos):
        fit = colmap.fix(photo, None, None)
        views.append(
            None if fit is None else ((*fit[0][:2], wrap(fit[0][2] - k * math.pi / 2)), fit[1])
        )
    placed = [k for k, v in enumerate(views) if v is not None]
    groups = [tuple(j for j in placed if agree(views[j][0], views[k][0])) for k in placed]
    if not groups:
        return None
    group = max(groups, key=lambda g: (len(g), sum(views[k][1] for k in g)))
    if len(group) < 2:
        return None
    weight = np.array([views[k][1] for k in group], float)
    poses = np.array([views[k][0] for k in group])
    x, y = weight @ poses[:, :2] / weight.sum()
    yaw = math.atan2(weight @ np.sin(poses[:, 2]), weight @ np.cos(poses[:, 2]))
    return Goal(float(x), float(y), yaw, views, group)


def sift_store(root: Path, floor: FloorMask) -> SiftStore:
    """The frozen map's SiftStore of the recording at ``root``."""
    camera = Camera({**CAMERA, "cy": CAMERA["cy"] + HORIZON_SHIFT_PX})
    return SiftStore(mapping.load_routes(root), camera, floor, root)


def links_path(root: Path, model: str, place_every: int) -> Path:
    """Where the SIFT link inliers of ``model`` at ``place_every`` are cached."""
    return root / "colmap" / f"links_{model}_p{place_every}.npz"


class SiftViews:
    """``view(row)``: the frozen map's SIFT view of the route and frame of a ``colmap`` row."""

    def __init__(self, colmap: ColmapMap, sift: SiftStore) -> None:
        self.colmap, self.sift = colmap, sift

    def view(self, row: int):
        return self.sift.view(int(self.colmap.route[row]), int(self.colmap.frame[row]))


class ColmapPlaceGraph(PlaceGraph):
    """PlaceGraph whose link filter counts the 3D points two images share (``ColmapMap.shared``)
    where the frozen map's counts SIFT inliers; with ``link_filter="sift"`` it counts those, on
    the views of ``sift``."""

    def __init__(
        self, colmap: ColmapMap, *, link_filter: str = "shared", sift: SiftStore | None = None, **kw
    ) -> None:
        self.link_filter, self.sift = link_filter, sift
        super().__init__(colmap, **kw)

    def _inliers(self, colmap: ColmapMap, links: np.ndarray, cache_path) -> np.ndarray:
        if self.link_filter == "sift":
            inliers = super()._inliers(SiftViews(colmap, self.sift), links, cache_path)
            self.sift.flush()
            return inliers
        return np.array([colmap.shared(self.row[a], self.row[b]) for a, b in links], int)


class ColmapLocaliser(Localiser):
    """``localiser.Localiser`` with ``ColmapMap.fix`` as its fix: searched where the base class
    searches (around the focus, else around the estimate, else everywhere when lost)."""

    def __init__(self, colmap: ColmapMap, camera: Camera, floor: FloorMask, motion: dict) -> None:
        super().__init__(None, camera, floor, motion=motion)
        self.colmap = colmap
        self.frame: np.ndarray | None = None
        self.fix_tries = 0
        """Fixes tried, and (``fix_found``) the ones the PnP placed."""
        self.fix_found = 0
        self.start_fix: tuple[Pose, int] | None = None
        """The first frame's fix over all images, kept (not applied), or None."""
        self.start_path: str | None = None
        """"local" once a local fix placed the start, "global" if the first START_TRIES all failed
        and the fix over all images did, "none" if that failed too; None until decided."""

    def step(self, frame: np.ndarray, action: str | None):
        self.frame = frame
        if self.ticks == 0:
            self.start_fix = self.colmap.fix(frame, None, None)
            if self.start_fix is None:
                print("start g: none", flush=True)
            else:
                print(
                    f"start g: {pose_text_of(self.start_fix[0])}, {self.start_fix[1]} inliers",
                    flush=True,
                )
        return super().step(frame, action)

    def _fix(self, view):
        if self.focus is not None:
            near, radius = self.focus, FIX_RADIUS_M
        elif self.lost:
            near, radius = None, None
        else:
            near, radius = self.pose[:2], max(FIX_RADIUS_M, 3 * self.sigma)
        self.fix_tries += 1
        found = self.colmap.fix(self.frame, near, radius)
        if found is None:
            if self.start_path is None and self.fix_tries == START_TRIES:
                self._start_globally()
            return None
        self.fix_found += 1
        if self.start_path is None:
            self.start_path = "local"
            print(f"start path: local fix, tick {self.ticks}", flush=True)
        return found[0], 1.0

    def _start_globally(self) -> None:
        """The first START_TRIES local fixes all failed: with the first frame's fix g, shift the
        estimate by g relative to the start (0, 0, 0) and replace; else fix this frame over all
        images and replace."""
        if self.start_fix is not None:
            pose, inliers = compose(self.start_fix[0], self.pose), self.start_fix[1]
            how = "g shift"
        else:
            found = self.colmap.fix(self.frame, None, None)
            if found is None:
                self.start_path = "none"
                print(f"start path: global fix failed, tick {self.ticks}, staying as is")
                return
            (pose, inliers), how = found, "global fix"
        self.start_path = "global"
        print(
            f"start path: {how}, tick {self.ticks}: {pose_text_of(pose)}, {inliers} inliers",
            flush=True,
        )
        self._apply(pose, replace=True)


def read_motion(root: Path, floor: FloorMask) -> dict[str, dict]:
    """``root``/motion.json (map_agent's cache), checked as map_agent.load_motion does."""
    path = root / MOTION_NAME
    if not path.exists():
        raise SystemExit(f"{path} is missing: run map_agent.py --test-local --data {root} first")
    motion = json.loads(path.read_text())
    caches.check(path, motion.pop("fingerprint", None), caches.fingerprint(caches.MOTION, floor))
    return motion


class ColmapMapAgent(MapAgent):
    def __init__(
        self,
        data: str | Path,
        *,
        config: Config | None = None,
        log_root: Path | None = None,
        model: str = MODEL,
        place_every: int = 1,
        link_filter: str = "sift",
    ) -> None:
        self.log_root = log_root
        self.config = config or Config()
        self.root = Path(data)
        self.goal_override = None
        self.floor = FloorMask.load(FLOOR_MASK_PATH)
        self.camera = Camera({**CAMERA, "cy": CAMERA["cy"] + HORIZON_SHIFT_PX})
        self.timings: dict[str, float] = {}
        """Seconds of each construction stage: map, motion, planner."""
        t = time.perf_counter()
        self.colmap = ColmapMap(self.root, model)
        self.timings["colmap map load"] = time.perf_counter() - t
        self.motion = read_motion(self.root, self.floor)
        t = time.perf_counter()
        self.planner = ColmapPlaceGraph(
            self.colmap,
            link_filter=link_filter,
            sift=sift_store(self.root, self.floor) if link_filter == "sift" else None,
            place_every=place_every,
            min_inliers=LINK_POINTS,
            cache_path=links_path(self.root, model, place_every),
            **planner_options(self.config, self.motion),
        )
        self.timings["planner"] = time.perf_counter() - t
        self.turn_rate = 3.4375
        self.reset()

    def setup(self, info) -> None:
        self.reset()
        self.check_camera(getattr(info, "camera", None))
        self.localiser = ColmapLocaliser(self.colmap, self.camera, self.floor, self.motion)
        t = time.perf_counter()
        found = find_goal(self.colmap, info.targets)
        self.timings["goal"] = time.perf_counter() - t
        for k, view in enumerate(found.views if found else []):
            print(f"goal view {k}: {view if view is None else (pose_text_of(view[0]), view[1])}")
        print(f"goal pose: {pose_text(found)}", flush=True)
        self.found_goal = self.goal = None if found is None else (found.x, found.y, found.yaw)
        if self.goal is not None:
            self.navigator = Navigator(
                self.planner,
                self.localiser,
                self.goal,
                lookahead_m=self.config.lookahead_m,
            )
        self.servo = Servo(self.camera.fx, cx=self.camera.cx, min_matches=SERVO_MIN_MATCHES)
        self.goal_features = [self.servo.features(t) for t in info.targets]
        if self.log_root is not None:
            self.run_log = RunLog(self.log_root / time.strftime("%Y%m%dT%H%M%S"))
            print(f"run log: {self.run_log.directory}", flush=True)

    def finish(self, result) -> None:
        super().finish(result)
        loc = self.localiser
        if loc is not None:
            c = loc.counts
            print(
                f"fixes: {c['accepted']} accepted, {c['held']} held, {c['rejected']} rejected "
                f"(held and dropped unconfirmed), {loc.fix_tries - loc.fix_found} of "
                f"{loc.fix_tries} tries not placed by PnP, {c['layout']} failed the layout check, "
                f"{loc.lost_events} lost events; seconds in fix: {self.colmap.timings}",
                flush=True,
            )


def pose_text_of(pose: Pose) -> str:
    return f"({pose[0]:.2f}, {pose[1]:.2f}) {math.degrees(pose[2]):.0f} deg"


def report_local(agent: ColmapMapAgent, root: Path) -> None:
    """Print what ``ColmapMapAgent`` built and what ``find_goal`` makes of ``root/target.jpg``."""
    t = time.perf_counter()
    found = find_goal(agent.colmap, goal_views(root))
    agent.timings["goal"] = time.perf_counter() - t
    print("stage wall time:")
    for name, seconds in agent.timings.items():
        print(f"  {name}: {seconds:.2f} s")
    print(f"images {len(agent.colmap)}, planner links {len(agent.planner.links)}")
    for k, view in enumerate(found.views if found else []):
        print(f"goal view {k}: {view if view is None else (pose_text_of(view[0]), view[1])}")
    print(f"goal pose: {pose_text(found)}")
    if found is not None:
        path = agent.planner.plan((0.0, 0.0, 0.0), (found.x, found.y, found.yaw))
        print(
            "initial plan: "
            + ("none" if path is None else f"{path.length:.2f} m, {len(path.nodes)} nodes")
        )


def main(argv: list[str] | None = None) -> None:
    parser = cli.parser(__doc__)
    parser.add_argument(
        "--test-local",
        action="store_true",
        help="load everything offline, print timings and the goal, and exit before any server call",
    )
    parser.add_argument("--data", default=None, help="exploration data directory")
    parser.add_argument(
        "--no-log", action="store_true", help="do not save the run's frames and events.jsonl"
    )
    parser.add_argument("--model", default=MODEL, help="the sparse/<model>/0 to navigate on")
    parser.add_argument("--place-every", type=int, default=1, help="keep every k-th stride image")
    parser.add_argument(
        "--link-filter",
        choices=("sift", "shared"),
        default="sift",
        help="extra links need 15 SIFT epipolar inliers (sift) or 15 shared 3D points (shared)",
    )
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    if args.test_local:
        root = local_data_dir(args)
        report_local(
            ColmapMapAgent(
                root,
                config=config_from(args),
                model=args.model,
                place_every=args.place_every,
                link_filter=args.link_filter,
            ),
            root,
        )
        return

    root = cli.exploration_data(args, args.data)
    challenge = cli.challenge(args)
    log_root = (
        None if args.no_log else ROOT / "data" / "logs" / "colmap" / challenge.replace(":", "-")
    )
    agent = ColmapMapAgent(
        root,
        config=config_from(args),
        log_root=log_root,
        model=args.model,
        place_every=args.place_every,
        link_filter=args.link_filter,
    )
    result = run(agent, challenge, **cli.run_options(args))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
