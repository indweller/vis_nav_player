"""
Where was the goal photographed from? The goal's four photos (the goal seen at yaw + 0, 90, 180,
270 degrees, from one place) each give a pose; view k looks 90 * k degrees to the left of the
goal's heading, so the goal's yaw is the view's less 90 * k degrees. Views whose goals
agree (within AGREE_M, AGREE_DEG) form a group; the group with the most inliers in all (ties: more
views) gives the goal, its view with the most inliers the pose (``Goal.group``, ``View.agrees``).
With frames, no two views agreeing falls back to "reloc"; that failing, to the single view with
the most inliers.

``find_goal`` (method "frames"): the exploration frames the map tracked (``frame_pose`` of
orb_map.npz) are retrieved with vlad.py's VLAD (the top TOP_K per photo), reranked by the
fundamental-matrix inliers of their SIFT matches, and the best PNP_TOP of them give the photo's
pose by PnP: the photo's keypoints against the frame's 3D points (the frame's depth image, camera
height geometry.CAMERA_HEIGHT). The photo's pose in the frame composed with the frame's planar pose
is the view's.

Method "reloc": each photo is localised on the atlas, RGB-D with the photos' camera height, in a
separate localisation instance (a process each, in parallel); the inliers are the relocalisation's.
"""

from __future__ import annotations

import math
import multiprocessing
import pickle
import re
import resource
import tempfile
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from geometry import CAMERA, CAMERA_HEIGHT, compose, wrap
from orbslam_nav import config
from orbslam_nav.build_map import frame_of, map_path, route_dirs, route_frames, suffix
from orbslam_nav.depth import depth_image
from orbslam_nav.frames import planar
from orbslam_nav.localiser import Localiser
from sklearn.cluster import KMeans
from vlad import VLADExtractor

TARGET_CAMERA_HEIGHT = 0.15
"""Metres from the floor to the camera of the goal photos (source/goal.py's)."""
TRIES = 10
"""Frames of a photo fed to relocalise before the view is given up."""
AGREE_M, AGREE_DEG = 0.2, 20.0
"""Two views' goals agree within this position and yaw."""
METHODS = ("frames", "reloc")
VLAD_CLUSTERS = 32
VLAD_STRIDE = 3
"""Every this many tracked frames are in the VLAD database."""
CODEBOOK_STRIDE = 30
"""The codebook is fitted on the descriptors of every this many tracked frames."""
TOP_K = 20
"""Frames kept per photo by VLAD, to be reranked."""
PNP_TOP = 5
"""Frames, best by fundamental-matrix inliers, whose PnP is solved."""
MATCH_RATIO = 0.8
PNP_PIXELS = 3.0
MIN_INLIERS = 12
"""PnP inliers a frame needs to place a photo."""
RELOCALISATION = re.compile(r"RELOC .* good=(-?\d+) accepted=1 ")


class View(NamedTuple):
    k: int
    pose: tuple[float, float, float] | None
    """The goal's pose by this view (yaw already turned back); None: not localised."""
    inliers: int
    """The accepted relocalisation's good matches."""
    agrees: bool
    """In the group that gave the goal."""


class Goal(NamedTuple):
    x: float
    y: float
    yaw: float
    """The goal's pose in the spawn frame (route 0's first keyframe), yaw the first view's."""
    k: int
    """The chosen view."""
    inliers: int
    views: list[View]
    group: tuple[int, ...] = ()
    """The views that agree on the goal (the chosen one among them)."""
    source: str = ""
    """How it was found: "vote" (frames, views agreeing), "reloc" (the photos relocalised) or
    "single view" (the frames' view with the most inliers)."""


def localise_view(conn, data: Path, photo: np.ndarray, k: int) -> None:
    """Child process: feed ``photo`` until it localises; sends (planar pose or None, inliers)."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log.txt"
        with config.captured_log(log):
            localiser = Localiser(data, TARGET_CAMERA_HEIGHT, {"Tracking.LogRelocalization": 1})
            pose = None
            for _ in range(TRIES):
                pose, ok = localiser.step(photo)
                if ok:
                    break
            else:
                pose = None
            localiser.close()
        good = [int(g) for g in RELOCALISATION.findall(log.read_text())]
    conn.send((pose, good[-1] if good else 0))


def tracked_frames(data: Path) -> tuple[list[Path], np.ndarray]:
    """The files and the spawn-frame planar poses ``(n, 3)`` of the frames the map tracked in
    the spawn keyframe's map (the only one sharing the spawn frame)."""
    with np.load(map_path(data)) as saved:
        spawn_map = saved["kf_map"][int(np.argmin(saved["kf_time"]))]
        keep = saved["frame_map"] == spawn_map
        route, index = frame_of(saved["frame_time"][keep], saved["lengths"])
        poses = saved["frame_pose"][keep]
    files = {r: route_frames(d) for r, d in enumerate(route_dirs(data))}
    return [files[r][i] for r, i in zip(route, index, strict=True)], poses


def rootsift(des: np.ndarray) -> np.ndarray:
    return np.sqrt(des / np.maximum(des.sum(axis=1, keepdims=True), 1e-12))


def vlad_database(data: Path, files: list[Path]) -> tuple[VLADExtractor, np.ndarray, np.ndarray]:
    """The VLAD extractor, the VLAD vectors of every VLAD_STRIDE-th of ``files`` and their
    indices, cached in <data>/orb_vlad.pkl."""
    cache = data / f"orb_vlad{suffix()}.pkl"
    extractor = VLADExtractor(VLAD_CLUSTERS)
    if cache.exists():
        saved = pickle.loads(cache.read_bytes())
        if saved["files"] == [str(f) for f in files]:
            extractor.codebook = saved["codebook"]
            return extractor, saved["vlad"], saved["rows"]
    sample = [extractor.describe(cv2.imread(str(f))) for f in files[::CODEBOOK_STRIDE]]
    stacked = np.vstack([d for d in sample if d is not None])
    print(
        f"vlad: codebook on {len(stacked)} descriptors, {len(files) // VLAD_STRIDE} frames",
        flush=True,
    )
    extractor.codebook = KMeans(VLAD_CLUSTERS, n_init=3, random_state=0).fit(stacked)
    rows = np.arange(0, len(files), VLAD_STRIDE)
    vectors = np.array([extractor.extract(cv2.imread(str(files[i]))) for i in rows], np.float32)
    cache.write_bytes(
        pickle.dumps(
            {
                "files": [str(f) for f in files],
                "codebook": extractor.codebook,
                "vlad": vectors,
                "rows": rows,
            }
        )
    )
    return extractor, vectors, rows


class Matched(NamedTuple):
    inliers: int
    """Fundamental-matrix inliers of the SIFT matches."""
    frame_points: np.ndarray
    """The frame's matched keypoints (n, 2) pixels."""
    photo_points: np.ndarray
    depth: np.ndarray


def match(sift, frame: np.ndarray, photo_kp: list, photo_des: np.ndarray) -> Matched | None:
    keys, des = sift.detectAndCompute(frame, None)
    if des is None or len(des) < 8 or len(photo_des) < 8:
        return None
    pairs = cv2.BFMatcher().knnMatch(rootsift(des), photo_des, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < MATCH_RATIO * p[1].distance]
    if len(good) < 8:
        return None
    a = np.float32([keys[m.queryIdx].pt for m in good])
    b = np.float32([photo_kp[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, 0.99)
    if mask is None:
        return None
    mask = mask.ravel().astype(bool)
    return Matched(int(mask.sum()), a[mask], b[mask], depth_image(frame, CAMERA_HEIGHT))


def photo_pose(found: Matched) -> tuple[tuple[float, float, float], int] | None:
    """The photo's planar pose in the frame, and the PnP inliers."""
    u, v = found.frame_points[:, 0], found.frame_points[:, 1]
    z = found.depth[
        np.clip(v.astype(int), 0, found.depth.shape[0] - 1),
        np.clip(u.astype(int), 0, found.depth.shape[1] - 1),
    ]
    ok = z > 0
    if ok.sum() < 6:
        return None
    ok_z = z[ok]
    objects = np.stack(
        [
            (u[ok] - CAMERA["cx"]) / CAMERA["fx"] * ok_z,
            (v[ok] - CAMERA["cy"]) / CAMERA["fy"] * ok_z,
            ok_z,
        ],
        1,
    )
    k = np.array([[CAMERA["fx"], 0, CAMERA["cx"]], [0, CAMERA["fy"], CAMERA["cy"]], [0, 0, 1]])
    solved, rvec, tvec, inliers = cv2.solvePnPRansac(
        objects, found.photo_points[ok], k, None, iterationsCount=300, reprojectionError=PNP_PIXELS
    )
    if not solved or inliers is None or len(inliers) < MIN_INLIERS:
        return None
    rotation = cv2.Rodrigues(rvec)[0]
    return planar(rotation.T, -rotation.T @ tvec.ravel()), len(inliers)


def frame_name(file: Path) -> str:
    """``"<route folder>/<frame>"`` of an exploration frame."""
    return f"{file.parent.name}/{file.stem}"


def view_pose(sift, extractor, vlads, rows, files, poses, photo: np.ndarray, trace=None):
    """The goal-photo's pose in the spawn frame and its PnP inliers; (None, 0) when no frame
    places it. ``trace`` (a list) gets what was tried: the VLAD-retrieved frames with the
    fundamental-matrix inliers of their SIFT matches (None: no match) and the PnP inliers of the
    best PNP_TOP of them (None: not placed)."""
    detail = {"retrieved": [], "pnp": [], "frame": None}
    if trace is not None:
        trace.append(detail)
    keys, des = sift.detectAndCompute(photo, None)
    if des is None:
        return None, 0
    similarity = vlads @ extractor.extract(photo)
    top = rows[np.argsort(-similarity)[:TOP_K]]
    matched = []
    for row in top:
        found = match(sift, cv2.imread(str(files[row])), keys, rootsift(des))
        detail["retrieved"].append(
            {"frame": frame_name(files[row]), "inliers": None if found is None else found.inliers}
        )
        if found is not None:
            matched.append((found.inliers, row, found))
    best = None
    for _, row, found in sorted(matched, key=lambda m: -m[0])[:PNP_TOP]:
        placed = photo_pose(found)
        detail["pnp"].append(
            {"frame": frame_name(files[row]), "inliers": None if placed is None else placed[1]}
        )
        if placed is not None and (best is None or placed[1] > best[1]):
            best = (compose(tuple(poses[row]), placed[0]), placed[1])
            detail["frame"] = frame_name(files[row])
    return best if best else (None, 0)


def agree(a: tuple, b: tuple) -> bool:
    """Whether two goal poses are within AGREE_M and AGREE_DEG."""
    return (
        math.hypot(a[0] - b[0], a[1] - b[1]) <= AGREE_M
        and abs(math.degrees(wrap(a[2] - b[2]))) <= AGREE_DEG
    )


def combine(
    found: list[tuple[tuple | None, int]], vote: bool = False, source: str = ""
) -> Goal | None:
    """The goal from each view's ``(pose of the view or None, inliers)``. The poses are the
    views' own: the yaw is turned back here. The views that agree (``agree``) with a view are its
    group. ``vote``: the group with the most inliers in all (ties: more views) gives the goal,
    and None when no two views agree; otherwise the group of the view with the most inliers. The
    goal is the pose of the group's view with the most inliers."""
    found = [
        (None if p is None else (p[0], p[1], wrap(p[2] - k * math.pi / 2)), n)
        for k, (p, n) in enumerate(found)
    ]
    localised = [k for k, (p, _) in enumerate(found) if p is not None]
    if not localised:
        return None
    groups = {k: [j for j in localised if agree(found[j][0], found[k][0])] for k in localised}

    def score(k: int) -> tuple[int, int]:
        return sum(found[j][1] for j in groups[k]), len(groups[k])

    seed = max(localised, key=score if vote else lambda k: found[k][1])
    if vote and len(groups[seed]) < 2:
        return None
    group = tuple(groups[seed])
    best = max(group, key=lambda j: found[j][1])
    x, y, yaw = found[best][0]
    views = [View(k, pose, n, k in group) for k, (pose, n) in enumerate(found)]
    return Goal(x, y, yaw, best, found[best][1], views, group, source)


def find_goal(
    data: Path, photos: list[np.ndarray], method: str = "frames", trace: list | None = None
) -> Goal | None:
    """The goal from its four BGR ``photos`` against the map of ``data``; None when no view
    places. ``method``: see the module doc. ``trace`` (a list) gets a dict per photo of the frames
    the "frames" method tried (``view_pose``)."""
    if method == "reloc":
        return find_goal_reloc(data, photos)
    files, poses = tracked_frames(data)
    extractor, vlads, rows = vlad_database(data, files)
    sift = cv2.SIFT_create()
    found = [view_pose(sift, extractor, vlads, rows, files, poses, p, trace) for p in photos]
    voted = combine(found, vote=True, source="vote")
    if voted is not None:
        return voted
    print("goal: no two views agree: relocalising the photos", flush=True)
    return find_goal_reloc(data, photos) or combine(found, source="single view")


def find_goal_reloc(data: Path, photos: list[np.ndarray]) -> Goal | None:
    """``find_goal`` by relocalisation on the atlas."""
    context = multiprocessing.get_context("spawn")
    running = []
    for k, photo in enumerate(photos):
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=localise_view, args=(child, data, photo, k))
        process.start()
        child.close()
        running.append((parent, process))
    found = []
    for parent, process in running:
        try:
            found.append(parent.recv())
        except EOFError:  # the child died
            found.append((None, 0))
        process.join()
    return combine(found, source="reloc")
