import math

import numpy as np
from geometry import CAMERA
from orbslam_nav.agent import WALL_M, wall_near
from orbslam_nav.orb_map_agent import MapLocaliser


def depth_with(value: float, fraction: float = 1.0) -> np.ndarray:
    depth = np.full((CAMERA["height"], CAMERA["width"]), 1.0)
    row, cx = int(CAMERA["cy"]) + 2, int(CAMERA["cx"])
    n = int(41 * fraction)
    depth[row, cx - 20 : cx - 20 + n] = value
    return depth


def test_wall_near_needs_known_near_depth_in_most_columns():
    assert wall_near(depth_with(WALL_M / 2))
    assert not wall_near(depth_with(2 * WALL_M))
    assert not wall_near(depth_with(0.0))  # unknown is not near
    assert not wall_near(depth_with(WALL_M / 2, 0.4))


class Inner:
    tracked = 0

    def __init__(self, depth):
        self.depth, self.poses = depth, iter([((1.0, 2.0, 0.5), True), (None, False)])

    def step(self, image, action=None):
        return next(self.poses)

    def close(self):
        pass


def test_map_localiser_gives_an_estimate_and_the_range_ahead():
    local = MapLocaliser(Inner(depth_with(WALL_M / 2)), floor=None)
    image = np.zeros((CAMERA["height"], CAMERA["width"], 3), np.uint8)
    e = local.step(image, None)
    assert (e.x, e.y, e.yaw) == (1.0, 2.0, 0.5) and not e.lost
    assert math.isclose(e.jump, math.hypot(1.0, 2.0))
    assert local.previous.points[len(local.previous.points) // 2][0] == 0.0
    e = local.step(image, "FORWARD")
    assert e.lost and (e.x, e.y) == (1.0, 2.0) and e.jump == 0.0
