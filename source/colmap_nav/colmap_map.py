"""
The offline COLMAP model of a recording as a map the online agent can localise on.

    ColmapMap(data)    # data/<id>/colmap/sparse/global_manhattan_bound/0, aligned by A

The model is aligned as planar_ba.align_to_map does (alignment A: z up, metric, in the map agent's
frame), so its planar poses are map-frame poses. Per registered stride image it keeps the
route, frame, planar pose, VLAD (the row of map_graph.npz's ``vlad``), and the keypoints that have
a 3D point (pixels, point id, point position, descriptor). ``poses`` (per route, stride images in
frame order) and ``grid`` (an occupancy grid of the 3D points between the floor and the wall
tops) are what planner.PlaceGraph reads of a frozen map; ``shared`` counts the 3D points two
images see.

``fix`` localises a frame: pycolmap SIFT on it, matched to the 3D-point keypoints of the images
most like it by VLAD, and an absolute pose from the matches with the fixed camera.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from colmap_nav import config
from colmap_nav.align import WORLD_PLANE, camera_arrays, parse_name, planar_poses
from colmap_nav.planar_ba import align_to_map, posed
from frozen_map import MAP_NAME
from geometry import MAP_RES, Pose, vlad

MODEL = "global_manhattan_bound"
TOP_K = 5
"""Images, best by VLAD, whose keypoints a frame is matched to."""
MIN_INLIERS = 15
"""Absolute pose inliers a fix needs."""
OCCUPIED_POINTS = 12
"""3D points in a grid cell for it to be occupied: the map has stray points along viewing rays,
and at 12 about 7% of the cameras sit in occupied cells (at 1, half of them)."""


class Grid:
    """The occupancy grid as planner.crosses_occupied and the navigator read it:
    ``occupied()[row, col]`` with the row along y, ``origin`` the corner and ``res`` the cell."""

    def __init__(self, xy: np.ndarray, res: float = MAP_RES) -> None:
        self.res = res
        self.origin = xy.min(axis=0) - res
        cell = np.floor((xy - self.origin) / res).astype(int)
        size = int(cell.max()) + 2  # square: the readers use shape[0] for both axes
        counts = np.zeros((size, size), int)
        np.add.at(counts, (cell[:, 1], cell[:, 0]), 1)
        self.cells = counts >= OCCUPIED_POINTS

    def occupied(self) -> np.ndarray:
        return self.cells


def rootsift_vlad(image: np.ndarray, sift: cv2.SIFT, centers: np.ndarray) -> np.ndarray | None:
    """The VLAD vector of a BGR ``image`` as frozen_map builds it (RootSIFT as geometry.wall_view
    makes it); None without keypoints."""
    _, des = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
    if des is None:
        return None
    return vlad(
        np.sqrt(des / (np.sum(des, axis=1, keepdims=True) + 1e-7)).astype(np.float32), centers
    )


@contextmanager
def read_only_database(path: Path) -> Iterator[pycolmap.Database]:
    """The database at ``path``, opened from a temporary copy: pycolmap has no read-only mode, and
    opening a database rewrites its bytes."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / path.name
        shutil.copyfile(path, copy)
        with pycolmap.Database.open(copy) as db:
            yield db


class ColmapMap:
    def __init__(self, data: Path, model: str = MODEL) -> None:
        data = Path(data)
        root = data / "colmap"
        recon = pycolmap.Reconstruction(root / "sparse" / model / "0")
        with np.load(data / MAP_NAME) as saved:
            agent = [saved[f"poses_{r}"] for r in range(int(saved["routes"]))]
            vlads, self.centers = saved["vlad"], saved["centers"]
        align_to_map(recon, agent)
        offset = np.concatenate([[0], np.cumsum([len(p) for p in agent])])

        images = sorted(posed(recon), key=lambda im: parse_name(im.name))
        names, centres, forward, _ = camera_arrays(images)
        poses = planar_poses(WORLD_PLANE, centres, forward)
        self.route = np.array([parse_name(n)[0] for n in names])
        self.frame = np.array([parse_name(n)[1] for n in names])
        self.pose_array = poses
        self.xy = poses[:, :2]
        self.vlad = vlads[offset[self.route] + self.frame].astype(np.float32)
        self.poses = [poses[self.route == r] for r in range(len(agent))]
        """Per route ``(images, 3)``: the registered stride images, in frame order."""

        self.point_ids, self.points, self.pixels, self.des = [], [], [], []
        with read_only_database(root / "database.db") as db:
            for im in images:
                has = np.array([p.has_point3D() for p in im.points2D], bool)
                ids = np.array([p.point3D_id for p in im.points2D], np.uint64)[has]
                self.point_ids.append(ids)
                self.points.append(
                    np.array([recon.points3D[int(i)].xyz for i in ids]).reshape(-1, 3)
                )
                self.pixels.append(np.array([p.xy for p in im.points2D]).reshape(-1, 2)[has])
                des = db.read_descriptors(im.image_id)
                self.des.append(pycolmap.FeatureDescriptors(des.type, des.data[has]))
        self.unique_ids = [np.unique(ids) for ids in self.point_ids]

        wall = np.array([p.xyz for p in recon.points3D.values()])
        low, high = config.WALL_Z_M
        self.grid = Grid(wall[(wall[:, 2] > low) & (wall[:, 2] < high), :2])

        self.camera = pycolmap.Camera.create_from_model_name(
            1, "PINHOLE", config.FX, config.WIDTH, config.HEIGHT
        )
        self.camera.params = [config.FX, config.FY, config.CX, config.CY]
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.use_gpu = False
        extraction.sift.max_num_features = config.MAX_FEATURES
        extraction.sift.peak_threshold = config.PEAK_THRESHOLD
        extraction.sift.domain_size_pooling = True
        self.extractor = pycolmap.FeatureExtractor.create(extraction, pycolmap.Device.cpu)
        matching = pycolmap.FeatureMatchingOptions()
        matching.use_gpu = False
        self.matcher = pycolmap.FeatureMatcher.create(matching, pycolmap.Device.cpu)
        self.sift = cv2.SIFT_create()
        self.estimation = pycolmap.AbsolutePoseEstimationOptions()
        self.estimation.ransac.max_error = config.FILTER_PX
        self.timings = {"extract": 0.0, "match": 0.0, "pose": 0.0}
        """Seconds spent in ``fix``, by stage."""

    def __len__(self) -> int:
        return len(self.xy)

    def shared(self, a: int, b: int) -> int:
        """3D points seen by both images ``a`` and ``b`` (rows)."""
        return len(np.intersect1d(self.unique_ids[a], self.unique_ids[b], assume_unique=True))

    def fix(
        self, image: np.ndarray, near_xy: tuple[float, float] | None, radius: float | None
    ) -> tuple[Pose, int] | None:
        """``(planar pose, inliers)`` of a BGR ``image``, or None: the candidates are the images
        within ``radius`` of ``near_xy`` (all if None), the TOP_K best by VLAD; the camera is
        the fixed one, the pose free, and it needs MIN_INLIERS inliers."""
        rows = np.arange(len(self))
        if near_xy is not None:
            rows = rows[np.hypot(*(self.xy - near_xy).T) <= radius]
        query = rootsift_vlad(image, self.sift, self.centers)
        if not len(rows) or query is None:
            return None
        top = rows[np.argsort(-(self.vlad[rows] @ query))[:TOP_K]]
        t = time.perf_counter()
        grey = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        keys, des = self.extractor.extract_from_uint8_array(grey)
        self.timings["extract"] += time.perf_counter() - t
        if not len(keys):
            return None
        keys = np.array([[k.x, k.y] for k in keys])
        t = time.perf_counter()
        pixels, points = [], []
        for n in top:
            if not len(self.des[n].data):
                continue
            pairs = self.matcher.match(None, des, None, self.des[n])
            pixels.append(keys[pairs[:, 0]])
            points.append(self.points[n][pairs[:, 1]])
        self.timings["match"] += time.perf_counter() - t
        if not pixels or sum(len(p) for p in pixels) < MIN_INLIERS:
            return None
        t = time.perf_counter()
        fit = pycolmap.estimate_and_refine_absolute_pose(
            np.concatenate(pixels).astype(float),
            np.concatenate(points),
            self.camera,
            self.estimation,
        )
        self.timings["pose"] += time.perf_counter() - t
        if fit is None or fit["num_inliers"] < MIN_INLIERS:
            return None
        r = fit["cam_from_world"].rotation.matrix()
        centre = -r.T @ fit["cam_from_world"].translation
        x, y, yaw = planar_poses(WORLD_PLANE, centre[None], r[2][None])[0]
        return (float(x), float(y), float(yaw)), int(fit["num_inliers"])
