"""
A path planner on the ORB-SLAM3 map: a graph over its keyframes (planar poses in the spawn
frame, frames.py), and a 2D occupancy grid from its map points.

Edges: consecutive keyframes of a route (the robot drove between them), and any two keyframes
within LINK_M of each other whose straight line crosses no occupied cell. The grid takes the map
points between the floor and the wall tops: a cell is occupied with OCCUPIED_POINTS of them.
A path costs its length in metres plus TURN_M_PER_RAD for each radian it turns; Dijkstra runs on
directed edges, so the turn between two edges is the one the robot makes.
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np
from geometry import CAMERA_HEIGHT, wrap
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.frames import Spawn, origin
from scipy.spatial import cKDTree

LINK_M = 0.25
"""Keyframes this near are linked when no wall is between them."""
MAX_STEP_M = 1.0
"""A route's consecutive keyframes further apart than this (a jump) are not linked."""
RES_M = 0.05
"""Occupancy grid cell, metres."""
MIN_HEIGHT_M, MAX_HEIGHT_M = 0.04, 0.32
"""Map points between these heights above the floor are walls (the walls are 0.30 m tall)."""
OCCUPIED_POINTS = 4
TURN_M_PER_RAD = 0.5
"""What a radian of turning costs, in metres: a LEFT / RIGHT tick turns 3.4 degrees, a FORWARD
tick drives 0.03 m."""


class Planner:
    def __init__(self, data: Path) -> None:
        with np.load(map_path(data)) as saved:
            time, tcw, lengths = saved["kf_time"], saved["kf_tcw"], saved["lengths"]
            main = saved["kf_map"][int(np.argmin(time))]  # only its frame is the spawn frame
            time, tcw = time[saved["kf_map"] == main], tcw[saved["kf_map"] == main]
            points = saved["points"][saved["point_map"] == main].astype(float)
        spawn = Spawn(origin(time, tcw))
        order = np.argsort(time)
        self.poses = spawn.poses(tcw[order])
        self.xy = self.poses[:, :2]
        route, _ = frame_of(time[order], lengths)
        self.grid, self.corner = occupancy(points, origin(time, tcw))
        self.tree = cKDTree(self.xy)
        edges = {
            (i, i + 1)
            for i in range(len(order) - 1)
            if route[i] == route[i + 1] and np.hypot(*(self.xy[i + 1] - self.xy[i])) <= MAX_STEP_M
        }
        edges |= {(i, j) for i, j in self.tree.query_pairs(LINK_M) if self.free_line(i, j)}
        self.adjacent: list[list[tuple[int, float, float]]] = [[] for _ in self.xy]
        """Per keyframe, its edges: (other keyframe, metres, direction)."""
        for i, j in edges:
            d = self.xy[j] - self.xy[i]
            length, direction = float(np.hypot(*d)), math.atan2(d[1], d[0])
            self.adjacent[i].append((j, length, direction))
            self.adjacent[j].append((i, length, wrap(direction + math.pi)))

    def occupied(self, xy: np.ndarray) -> np.ndarray:
        """Whether each of the ``(n, 2)`` points is in an occupied grid cell."""
        cell = np.floor((xy - self.corner) / RES_M).astype(int)
        inside = ((cell >= 0) & (cell < self.grid.shape)).all(axis=1)
        out = np.zeros(len(xy), bool)
        out[inside] = self.grid[cell[inside, 0], cell[inside, 1]]
        return out

    def free_line(self, i: int, j: int) -> bool:
        """Whether the segment between keyframes ``i`` and ``j`` crosses no occupied cell."""
        a, b = self.xy[i], self.xy[j]
        n = max(int(np.hypot(*(b - a)) / (RES_M / 2)), 1) + 1
        line = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
        return not self.occupied(line).any()

    def nearest(self, xy) -> int:
        """The keyframe nearest ``xy``."""
        return int(self.tree.query(xy)[1])

    def plan(self, pose, goal, avoid=()) -> np.ndarray | None:
        """The ``(n, 2)`` keyframe positions of the cheapest path from the keyframe nearest
        ``pose`` (x, y, yaw) to the one nearest ``goal`` (x, y), through none of the keyframes
        in ``avoid`` (but its ends); None if there is none."""
        start, end = self.nearest(pose[:2]), self.nearest(goal[:2])
        if start == end:
            return self.xy[[start]]
        queue: list = []
        best: dict[tuple[int, int], float] = {}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {}
        for j, length, direction in self.adjacent[start]:
            if j in avoid and j != end:
                continue
            cost = length + TURN_M_PER_RAD * abs(wrap(direction - pose[2]))
            heapq.heappush(queue, (cost, start, j, direction, None))
        while queue:
            cost, i, j, direction, before = heapq.heappop(queue)
            if (i, j) in best:
                continue
            best[(i, j)], parent[(i, j)] = cost, before
            if j == end:
                nodes, edge = [j], (i, j)
                while edge is not None:
                    nodes.append(edge[0])
                    edge = parent[edge]
                return self.xy[nodes[::-1]]
            for k, length, ahead in self.adjacent[j]:
                if (j, k) not in best and (k not in avoid or k == end):
                    step = cost + length + TURN_M_PER_RAD * abs(wrap(ahead - direction))
                    heapq.heappush(queue, (step, j, k, ahead, (i, j)))
        return None


def occupancy(points: np.ndarray, tcw0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The occupancy grid of the map ``points`` (map frame; ``tcw0``: the spawn keyframe's
    world-to-camera pose) in the spawn frame: ``(grid[x, y], xy of its corner)``."""
    cam = points @ tcw0[:3, :3].T + tcw0[:3, 3]  # x right, y down, z ahead; the floor is at y = h
    height = CAMERA_HEIGHT - cam[:, 1]
    wall = cam[(height >= MIN_HEIGHT_M) & (height <= MAX_HEIGHT_M)]
    xy = np.column_stack([wall[:, 2], -wall[:, 0]])
    corner = xy.min(axis=0) - RES_M
    cell = np.floor((xy - corner) / RES_M).astype(int)
    counts = np.zeros(cell.max(axis=0) + 2, int)
    np.add.at(counts, (cell[:, 0], cell[:, 1]), 1)
    return counts >= OCCUPIED_POINTS, corner
