"""
A pose-free map from exploration data: frames, the action behind each frame, and the camera.
No true poses, no simulator.

1. Odometry. Per tick, geometry.visual_odometry between consecutive frames (SIFT matches on
   the walls, ranged by the floor-wall boundary, a RANSAC rigid fit). Where it fails, or gives
   more than MAX_STEP_M / MAX_STEP_DEG, the action's calibrate_motion mean stands in. The
   integrated yaw is snapped to manhattan_yaw (the nearest axis-aligned yaw) when that is confident.
   Every route starts at the spawn, (0, 0, 0) for route 0; the others take route 0's position
   and the yaw of the SIFT match of their first frame to route 0's first START_FRAMES. The
   spawn's heading is taken to lie along a maze axis.
2. Loop closures. geometry.vlad (VLAD_CLUSTERS centres fitted on these frames) of every
   NODE_EVERY-th frame; for every QUERY_EVERY-th, the TOP_K nearest nodes, not within
   EXCLUDE_TICKS of it on its route; kept with MIN_SIFT_INLIERS epipolar SIFT inliers, and a
   relative pose from the wall keypoints' rigid fit.
3. Pose graph over the nodes (every NODE_EVERY-th frame): odometry edges composed between
   them, closure edges, and a prior on each route's start; scipy least_squares with a Huber
   loss. Closures more than PRE_GATE_M / PRE_GATE_DEG from the dead reckoning are left out;
   after a solve, those that disagree with the poses by MAX_CLOSURE_M / MAX_CLOSURE_DEG are
   dropped and the graph solved again, up to ROUNDS times.
4. An OccupancyMap of the nodes' wall points within GRID_MAX_RANGE at the poses.

``build`` returns the "odom" variant (the dead reckoning, no closures) and the "graph" one.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from geometry import (
    MANHATTAN_CONFIDENCE,
    Camera,
    FloorMask,
    OccupancyMap,
    Pose,
    WallView,
    between,
    calibrate_motion,
    clip_range,
    compose,
    epipolar_inliers,
    manhattan_yaw,
    match_features,
    relative_pose,
    snap,
    transform,
    visual_odometry,
    vlad,
    wall_view,
    wrap,
)
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from servo import Servo
from sklearn.cluster import KMeans
from tqdm import tqdm

NODE_EVERY = 5
"""Frames between pose-graph nodes (and map scans)."""
QUERY_EVERY = 10
TOP_K = 10
EXCLUDE_TICKS = 100
MIN_SIFT_INLIERS = 30
MAX_CLOSURE_M = 1.0
MAX_CLOSURE_DEG = 45.0
PRE_GATE_M, PRE_GATE_DEG = 1.0, 30.0
"""A closure further than this from the dead reckoning is left out of the first solve: the
yaw is locked to the maze's axes and the position drifts ~1 %, while a closure between
perpendicular or repeated walls of one texture fits well and can be 90 degrees out; a few
dozen of those, agreeing, bend a graph they are part of past what the check after it can see."""
ROUNDS = 3
"""Solves, each without the closures the last left more than MAX_CLOSURE_M / _DEG out."""
GRID_MAX_RANGE = 0.8
"""Wall points beyond this range, metres, are left out of the map: a row of the wall's foot is
~0.05 m of range at 0.8 m, ~0.12 m at 1.5 m."""
MAX_STEP_M, MAX_STEP_DEG = 0.1, 45.0
"""A visual odometry step further than this is a failure: a tick drives 0.03 m or turns 3.4
degrees, or, against a wall, turns the robot ten degrees without moving it, so the action's
mean cannot gate it. At capture_every 3 a wall slide turns it 21-30 degrees between frames: a
gate below that rejects valid steps, the yaw drifts and the snap then locks onto the
wrong axis."""
START_FRAMES = 60
"""Route 0's frames a later route's first frame is matched against, for its start yaw."""
START_MIN_INLIERS = 15
VLAD_CLUSTERS = 128
"""The loop closures' VLAD codebook size."""
CODEBOOK_DESCRIPTORS = 100_000
HORIZON_SHIFT_PX = 1.0
"""Rows added to the camera's cy for the wall ranges. geometry.ranges reads the floor-wall
boundary as a pixel-corner coordinate against a pixel-centre cy, and the wall's foot is on
average half a row above the boundary: unshifted, ranges (and so visual odometry) read ~5%
short of a forward tick's 0.03 m on mazes 7-9 (0.99 shifted)."""
ODOM_SIGMA_M, ODOM_SIGMA_DEG = 0.0073, 0.97
"""A node-to-node odometry edge's spread: the measured per-frame visual odometry error (3.3 mm,
0.43 degrees per axis) times sqrt(NODE_EVERY). A looser
spread lets a few mutually consistent aliased closures (the same wall texture elsewhere) bend the
graph."""
CLOSURE_SIGMA_M, CLOSURE_SIGMA_DEG = 0.05, 2.0
START_SIGMA_M, START_SIGMA_DEG = 0.001, 3.0
"""A route's start prior: the position is exact; the yaw is as sure as the SIFT match."""
HUBER_SCALE = 2.0
"""The Huber loss's knee, in spreads."""


class Images:
    """A route's frames, read from ``paths`` on indexing."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:
        return cv2.imread(str(self.paths[i]))


@dataclass
class Route:
    frames: Sequence[np.ndarray]
    """Indexable by frame."""
    actions: list[str | None]
    """Per frame, the single movement that led to it (None: none or several, or the start)."""


def load_routes(root: Path) -> list[Route]:
    """The routes of a Simulator.record() directory, from ``traj_<i>/data_info.json`` and the
    frames only."""
    directories = sorted(
        (d for d in Path(root).iterdir() if d.is_dir() and d.name.startswith("traj_")),
        key=lambda d: int(d.name.split("_")[1]),
    )
    routes = []
    for directory in directories:
        records = json.loads((directory / "data_info.json").read_text())
        moves = ("FORWARD", "BACKWARD", "LEFT", "RIGHT")
        actions = [r["action"][0] if len(r["action"]) == 1 else None for r in records]
        routes.append(
            Route(
                Images([directory / r["image"] for r in records]),
                [a if a in moves else None for a in actions],
            )
        )
    return routes


@dataclass
class Closure:
    a: tuple[int, int]
    """``(route, frame)`` of the earlier node."""
    b: tuple[int, int]
    pose: Pose
    """The pose of b in a's frame."""
    sift_inliers: int
    wall_inliers: int
    accepted: bool = False


@dataclass
class Variant:
    poses: list[np.ndarray]
    """Per route, ``(nodes, 3)`` map-frame poses at frames 0, NODE_EVERY, ..."""
    grid: OccupancyMap


@dataclass
class MapResult:
    variants: dict[str, Variant]
    closures: list[Closure]
    candidates: int
    """VLAD candidate pairs looked at."""
    seconds: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    dead_reckoned: list[np.ndarray] = field(default_factory=list)
    """Per route, the ``(frames, 3)`` odometry poses (every frame, before the graph)."""
    codebook: np.ndarray | None = None
    """The VLAD codebook's ``(clusters, 128)`` centres, when the graph variant was built."""

    def save(self, directory: Path, prefix: str) -> None:
        """Each variant's occupancy grid to ``<directory>/<prefix>_<variant>.npz``."""
        for name, variant in self.variants.items():
            variant.grid.save(Path(directory) / f"{prefix}_{name}.npz")


class Timer:
    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


# -- motion


class Concatenated:
    def __init__(self, parts: Sequence[Sequence[np.ndarray]]) -> None:
        self.parts = parts
        self.offsets = np.cumsum([0, *(len(p) for p in parts)])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, i: int) -> np.ndarray:
        part = int(np.searchsorted(self.offsets, i, side="right")) - 1
        return self.parts[part][i - int(self.offsets[part])]


def calibrate(routes: list[Route], camera: Camera, floor: FloorMask) -> dict[str, dict]:
    """calibrate_motion over all the routes; BACKWARD, if there is none, as FORWARD reversed."""
    frames = Concatenated([r.frames for r in routes])
    actions = [a for r in routes for a in [None, *r.actions[1:]]]
    motion = calibrate_motion(frames, actions, camera, floor)
    if "FORWARD" in motion and "BACKWARD" not in motion:
        f = motion["FORWARD"]
        motion["BACKWARD"] = {**f, "dx": -f["dx"], "dy": -f["dy"], "dyaw": -f["dyaw"]}
    return motion


# -- odometry


@dataclass
class Node:
    """What a node frame keeps for the later stages."""

    view: WallView
    local: np.ndarray
    """Its wall points within GRID_MAX_RANGE."""


@dataclass
class Tracked:
    poses: np.ndarray
    """``(frames, 3)`` dead-reckoned poses."""
    nodes: list[Node]
    """Per node (frame 0, NODE_EVERY, ...)."""
    counts: dict[str, int]


def odometry(
    route: Route,
    start: Pose,
    camera: Camera,
    floor: FloorMask,
    motion: dict[str, dict],
    *,
    progress: str = "",
) -> Tracked:
    """Dead reckoning along ``route`` from ``start``: visual odometry per tick, the action's
    mean motion where it fails, and the yaw snapped to the maze's axes."""
    sift = cv2.SIFT_create()
    rng = np.random.default_rng(0)
    counts = {"visual": 0, "fallback": 0, "snapped": 0}
    poses = np.empty((len(route.frames), 3))
    nodes: list[Node] = []
    pose = start
    previous = None
    for i in tqdm(range(len(route.frames)), desc=progress, leave=False):
        view = wall_view(route.frames[i], camera, floor, sift)
        yaw_m, confidence = manhattan_yaw(view.points)
        if previous is not None:
            action = route.actions[i]
            expected = motion.get(action) if action else None
            step = visual_odometry(previous, view, rng)
            if step is not None and not plausible(step):
                step = None
            if step is None:
                counts["fallback"] += 1
                step = (expected["dx"], expected["dy"], expected["dyaw"]) if expected else (0, 0, 0)
            else:
                counts["visual"] += 1
            pose = compose(pose, step)
            if confidence >= MANHATTAN_CONFIDENCE:
                pose = (pose[0], pose[1], snap(pose[2], yaw_m))
                counts["snapped"] += 1
        poses[i] = pose
        if i % NODE_EVERY == 0:
            nodes.append(Node(view, clip_range(view.points, GRID_MAX_RANGE)))
        previous = view
    return Tracked(poses, nodes, counts)


def plausible(step: Pose) -> bool:
    """Whether a visual odometry ``step`` is within MAX_STEP_M and MAX_STEP_DEG."""
    return math.hypot(step[0], step[1]) <= MAX_STEP_M and abs(step[2]) <= math.radians(MAX_STEP_DEG)


def start_yaw(first: WallView, reference: list[tuple[WallView, float]], cx: float, fx: float):
    """The yaw of a route's first frame ``first`` from the SIFT match to the reference frames
    ``(view, yaw)``: the one with most inliers, its yaw plus the bearing offset; None below
    START_MIN_INLIERS."""
    servo = Servo(fx, cx=cx, min_matches=START_MIN_INLIERS)
    best = None
    for view, yaw in reference:
        offset, inliers = servo.offset((first.pixels, first.des), (view.pixels, view.des), cx)
        if offset is not None and (best is None or inliers > best[0]):
            best = inliers, yaw + math.radians(offset)
    return None if best is None else best[1]


# -- loop closures


def fit_codebook(nodes: list[Node]) -> np.ndarray:
    """The VLAD codebook's ``(VLAD_CLUSTERS, 128)`` centres: k-means over up to
    CODEBOOK_DESCRIPTORS of the nodes' descriptors."""
    descriptors = np.vstack([n.view.des for n in nodes if n.view.des is not None])
    rng = np.random.default_rng(0)
    if len(descriptors) > CODEBOOK_DESCRIPTORS:
        descriptors = descriptors[rng.choice(len(descriptors), CODEBOOK_DESCRIPTORS, False)]
    kmeans = KMeans(n_clusters=VLAD_CLUSTERS, n_init=1, max_iter=100, random_state=42)
    return kmeans.fit(descriptors).cluster_centers_.astype(np.float32)


def find_closures(tracked: list[Tracked], timer: Timer) -> tuple[list[Closure], int, np.ndarray]:
    """Verified loop closures between the routes' nodes, the candidates looked at, and the
    VLAD codebook's centres fitted on the nodes."""
    index = [(r, k) for r, t in enumerate(tracked) for k in range(len(t.nodes))]
    nodes = [tracked[r].nodes[k] for r, k in index]
    with timer.stage("vlad"):
        centers = fit_codebook(nodes)
        database = np.array([vlad(n.view.des, centers) for n in nodes], np.float32)
    route = np.array([r for r, _ in index])
    frame = np.array([k * NODE_EVERY for _, k in index])
    queries = [q for q, (_, k) in enumerate(index) if (k * NODE_EVERY) % QUERY_EVERY == 0]
    rng = np.random.default_rng(0)
    closures: list[Closure] = []
    candidates = 0
    seen: set[tuple[int, int]] = set()
    with timer.stage("closures"):
        similarity = database[queries] @ database.T
        for row, q in enumerate(tqdm(queries, desc="closures", leave=False)):
            same_route = (route == route[q]) & (np.abs(frame - frame[q]) < EXCLUDE_TICKS)
            scores = np.where(same_route | ~database.any(axis=1), -np.inf, similarity[row])
            if not database[q].any():
                continue
            top = np.argsort(-scores)[:TOP_K]
            for c in top[np.isfinite(scores[top])]:
                a, b = (int(c), q) if (route[c], frame[c]) < (route[q], frame[q]) else (q, int(c))
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                candidates += 1
                closure = verify(nodes[a].view, nodes[b].view, index[a], index[b], rng)
                if closure is not None:
                    closures.append(closure)
    return closures, candidates, centers


def verify(
    va: WallView, vb: WallView, ia: tuple[int, int], ib: tuple[int, int], rng
) -> Closure | None:
    """A Closure from node ``ia`` to ``ib`` if their views have MIN_SIFT_INLIERS epipolar
    inliers and the wall keypoints among them fit a rigid motion."""
    matches = match_features(va, vb)
    if len(matches) < MIN_SIFT_INLIERS:
        return None
    inliers = epipolar_inliers(va, vb, matches)
    if inliers.sum() < MIN_SIFT_INLIERS:
        return None
    fit = relative_pose(va, vb, matches[inliers], rng)
    if fit is None:
        return None
    return Closure(
        (ia[0], ia[1] * NODE_EVERY), (ib[0], ib[1] * NODE_EVERY), fit[0], int(inliers.sum()), fit[1]
    )


# -- the pose graph


def optimise(
    initial: np.ndarray,
    edges: np.ndarray,
    measured: np.ndarray,
    sigma: np.ndarray,
    anchors: np.ndarray,
    anchor_poses: np.ndarray,
) -> np.ndarray:
    """Poses ``(n, 3)`` minimising the Huber loss of the whitened residuals of the edges
    ``(i, j)`` against the ``measured`` pose of j in i's frame (``sigma``: ``(m, 2)``,
    metres and radians) and of the ``anchors`` (node indices) against ``anchor_poses``."""
    n = len(initial)
    i, j = edges.T
    anchor_sigma = np.array([START_SIGMA_M, START_SIGMA_M, math.radians(START_SIGMA_DEG)])

    def residuals(x: np.ndarray) -> np.ndarray:
        p = x.reshape(n, 3)
        c, s = np.cos(p[i, 2]), np.sin(p[i, 2])
        d = p[j, :2] - p[i, :2]
        local = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)
        edge = np.column_stack(
            [
                (local - measured[:, :2]) / sigma[:, :1],
                wrap(p[j, 2] - p[i, 2] - measured[:, 2]) / sigma[:, 1],
            ]
        )
        start = (p[anchors] - anchor_poses) / anchor_sigma
        start[:, 2] = wrap(p[anchors, 2] - anchor_poses[:, 2]) / anchor_sigma[2]
        return np.concatenate([edge.ravel(), start.ravel()])

    m = len(edges)
    e_rows = (
        3 * np.arange(m)[:, None, None] + np.arange(3)[None, :, None] + np.zeros((1, 1, 6), int)
    )
    e_cols = np.concatenate([3 * i[:, None] + np.arange(3), 3 * j[:, None] + np.arange(3)], axis=1)
    e_cols = e_cols[:, None, :] + np.zeros((1, 3, 1), int)
    a_rows = 3 * m + 3 * np.arange(len(anchors))[:, None] + np.arange(3)
    a_cols = 3 * anchors[:, None] + np.arange(3)
    rows = np.concatenate([e_rows.ravel(), a_rows.ravel()])
    cols = np.concatenate([e_cols.ravel(), a_cols.ravel()])
    shape = (3 * m + 3 * len(anchors), 3 * n)
    sparsity = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
    a_data = (1.0 / np.tile(anchor_sigma, len(anchors))).reshape(-1, 3)

    def jacobian(x: np.ndarray) -> csr_matrix:
        """d residuals / d x: an edge's rows hold d/d(x_i, y_i, yaw_i, x_j, y_j, yaw_j)."""
        p = x.reshape(n, 3)
        c, s = np.cos(p[i, 2]), np.sin(p[i, 2])
        d = p[j, :2] - p[i, :2]
        lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        sx, sa = sigma[:, 0], sigma[:, 1]
        z = np.zeros(m)
        data = np.stack(
            [
                np.stack([-c / sx, -s / sx, ly / sx, c / sx, s / sx, z], axis=1),
                np.stack([s / sx, -c / sx, -lx / sx, -s / sx, c / sx, z], axis=1),
                np.stack([z, z, -1 / sa, z, z, 1 / sa], axis=1),
            ],
            axis=1,
        )
        return csr_matrix(
            (np.concatenate([data.ravel(), a_data.ravel()]), (rows, cols)), shape=shape
        )

    result = least_squares(
        residuals,
        initial.ravel(),
        jac=jacobian,
        jac_sparsity=sparsity,
        loss="huber",
        f_scale=HUBER_SCALE,
        x_scale="jac",
    )
    return result.x.reshape(n, 3)


def optimise_gtsam(initial, edges, measured, sigma, anchors, anchor_poses, *, diagnostics=None):
    """Teammate's Pose2/LM formulation; factor-wise Huber differs from SciPy's loss."""
    try:
        import gtsam
    except ImportError as error:
        raise RuntimeError(
            "GTSAM is unavailable; install with uv sync --locked --extra gtsam"
        ) from error

    graph = gtsam.NonlinearFactorGraph()
    huber = gtsam.noiseModel.mEstimator.Huber.Create(HUBER_SCALE)
    for (i, j), (x, y, yaw), (sm, sa) in zip(edges, measured, sigma, strict=True):
        noise = gtsam.noiseModel.Robust.Create(
            huber, gtsam.noiseModel.Diagonal.Sigmas(np.array([sm, sm, sa]))
        )
        graph.add(gtsam.BetweenFactorPose2(int(i), int(j), gtsam.Pose2(x, y, yaw), noise))
    prior = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([START_SIGMA_M, START_SIGMA_M, math.radians(START_SIGMA_DEG)])
    )
    for k, pose in zip(anchors, anchor_poses, strict=True):
        graph.add(gtsam.PriorFactorPose2(int(k), gtsam.Pose2(*pose), prior))
    values = gtsam.Values()
    for k, pose in enumerate(initial):
        values.insert(k, gtsam.Pose2(*pose))
    params = gtsam.LevenbergMarquardtParams()
    params.setVerbosityLM("SUMMARY")
    before = graph.error(values)
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
    result = optimizer.optimize()
    after = graph.error(result)
    iterations = int(optimizer.iterations())
    max_iterations = int(params.getMaxIterations())
    if diagnostics is not None:
        diagnostics.update(
            initial_error=float(before),
            final_error=float(after),
            iterations=iterations,
            max_iterations=max_iterations,
            status="optimizer returned; detailed termination reason unavailable",
        )
    if not np.isfinite(after) or after > before + 1e-8 * max(1.0, abs(before)):
        raise RuntimeError(
            f"GTSAM optimization failed: initial error {before}, final error {after}"
        )
    if iterations >= max_iterations:
        raise RuntimeError(f"GTSAM reached its iteration limit ({max_iterations}); inspect output")
    out = np.array(
        [[p.x(), p.y(), p.theta()] for p in (result.atPose2(k) for k in range(len(initial)))]
    )
    if not np.isfinite(out).all():
        raise RuntimeError("GTSAM returned non-finite poses")
    out[:, 2] = initial[:, 2] + wrap(out[:, 2] - initial[:, 2])
    print(f"GTSAM LM: initial error={before:.9g}, final error={after:.9g}", flush=True)
    return out


SOLVERS = {"scipy": optimise, "gtsam": optimise_gtsam}


def solve(
    tracked: list[Tracked], starts: list[Pose], closures: list[Closure], *, solver: str = "scipy"
) -> list[np.ndarray]:
    """Per route, the node poses optimised with ``closures``."""
    sizes = [len(t.nodes) for t in tracked]
    first = np.concatenate([[0], np.cumsum(sizes)])
    initial = np.concatenate([t.poses[::NODE_EVERY] for t in tracked])
    edges, measured, sigma = [], [], []
    odom_sigma = (ODOM_SIGMA_M, math.radians(ODOM_SIGMA_DEG))
    for r, t in enumerate(tracked):
        nodes = t.poses[::NODE_EVERY]
        for k in range(len(nodes) - 1):
            edges.append((first[r] + k, first[r] + k + 1))
            measured.append(between(tuple(nodes[k]), tuple(nodes[k + 1])))
            sigma.append(odom_sigma)
    for c in closures:
        edges.append((first[c.a[0]] + c.a[1] // NODE_EVERY, first[c.b[0]] + c.b[1] // NODE_EVERY))
        measured.append(c.pose)
        sigma.append((CLOSURE_SIGMA_M, math.radians(CLOSURE_SIGMA_DEG)))
    solved = SOLVERS[solver](
        initial,
        np.array(edges),
        np.array(measured),
        np.array(sigma),
        first[:-1],
        np.array(starts),
    )
    return [solved[first[r] : first[r + 1]] for r in range(len(tracked))]


def consistent(
    closure: Closure,
    poses: list[np.ndarray],
    max_m: float = MAX_CLOSURE_M,
    max_deg: float = MAX_CLOSURE_DEG,
) -> bool:
    """Whether ``closure`` agrees with the node ``poses`` within MAX_CLOSURE_M / _DEG."""
    pa = tuple(poses[closure.a[0]][closure.a[1] // NODE_EVERY])
    pb = tuple(poses[closure.b[0]][closure.b[1] // NODE_EVERY])
    x, y, yaw = between(pa, pb)
    return math.hypot(x - closure.pose[0], y - closure.pose[1]) <= max_m and abs(
        wrap(yaw - closure.pose[2])
    ) <= math.radians(max_deg)


def solve_rounds(
    tracked: list[Tracked], starts: list[Pose], closures: list[Closure], *, solver: str = "scipy"
) -> tuple[list[np.ndarray], list[Closure]]:
    """The node poses and the closures kept: those within PRE_GATE_M / _DEG of the dead
    reckoning, then solved and filtered by ``consistent`` for up to ROUNDS rounds."""
    dead_reckoned = [t.poses[::NODE_EVERY] for t in tracked]
    kept = [c for c in closures if consistent(c, dead_reckoned, PRE_GATE_M, PRE_GATE_DEG)]
    for _ in range(ROUNDS):
        poses = solve(tracked, starts, kept, solver=solver)
        agreeing = [c for c in kept if consistent(c, poses)]
        if len(agreeing) == len(kept):
            return poses, kept
        kept = agreeing
    return solve(tracked, starts, kept, solver=solver), kept


def corrected_frame_poses(dead: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Apply each optimized node's correction to its following recorded frames."""
    poses = np.empty_like(dead)
    for f in range(len(dead)):
        n = f // NODE_EVERY
        base = n * NODE_EVERY
        step = between(tuple(dead[base]), tuple(dead[f]))
        poses[f] = compose(tuple(nodes[n]), step)
    return poses


def make_grid(tracked: list[Tracked], poses: list[np.ndarray]) -> OccupancyMap:
    extent = 0.0
    for t, route_poses in zip(tracked, poses, strict=True):
        frames = corrected_frame_poses(t.poses, route_poses)
        if len(frames):
            if not np.isfinite(frames[:, :2]).all():
                raise ValueError("nonfinite reconstructed robot position")
            extent = max(extent, float(np.max(np.abs(frames[:, :2]))))
        for node, pose in zip(t.nodes, route_poses, strict=True):
            local = node.local[np.isfinite(node.local).all(axis=1)]
            if len(local):
                world = transform(tuple(pose), local)
                extent = max(extent, float(np.max(np.abs(world))))
    grid = OccupancyMap.adaptive(extent)
    for t, route_poses in zip(tracked, poses, strict=True):
        for node, pose in zip(t.nodes, route_poses, strict=True):
            grid.add_scan(tuple(pose), node.local)
    return grid


# -- all of it


def build(
    routes: list[Route],
    camera_dict: dict,
    floor: FloorMask | None = None,
    *,
    variants: Sequence[str] = ("odom", "graph"),
    solver: str = "scipy",
) -> MapResult:
    """The maps of ``variants`` ("odom", "graph") from the exploration ``routes``."""
    camera = Camera({**camera_dict, "cy": camera_dict["cy"] + HORIZON_SHIFT_PX})
    floor = floor or FloorMask.load()
    timer = Timer()

    with timer.stage("calibration"):
        motion = calibrate(routes, camera, floor)

    tracked: list[Tracked] = []
    starts: list[Pose] = []
    with timer.stage("odometry"):
        for r, route in enumerate(routes):
            yaw = 0.0
            if r:
                first = wall_view(route.frames[0], camera, floor)
                reference = [
                    (tracked[0].nodes[k].view, float(tracked[0].poses[k * NODE_EVERY, 2]))
                    for k in range(min(START_FRAMES // NODE_EVERY + 1, len(tracked[0].nodes)))
                ]
                found = start_yaw(first, reference, camera.cx, camera.fx)
                yaw = 0.0 if found is None else found
                yaw_m, confidence = manhattan_yaw(first.points)
                if confidence >= MANHATTAN_CONFIDENCE:
                    yaw = snap(yaw, yaw_m)
            starts.append((0.0, 0.0, yaw))
            tracked.append(
                odometry(route, starts[-1], camera, floor, motion, progress=f"route {r}")
            )

    result = MapResult({}, [], 0)
    result.counts = {k: sum(t.counts[k] for t in tracked) for k in tracked[0].counts}
    result.dead_reckoned = [t.poses for t in tracked]
    if "odom" in variants:
        with timer.stage("grid"):
            poses = [t.poses[::NODE_EVERY] for t in tracked]
            result.variants["odom"] = Variant(poses, make_grid(tracked, poses))
    if "graph" in variants:
        closures, result.candidates, result.codebook = find_closures(tracked, timer)
        with timer.stage("optimise"):
            poses, kept = solve_rounds(tracked, starts, closures, solver=solver)
            for c in kept:
                c.accepted = True
        with timer.stage("grid"):
            result.variants["graph"] = Variant(poses, make_grid(tracked, poses))
        result.closures = closures
    result.seconds = timer.seconds
    return result
