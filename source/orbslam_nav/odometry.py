"""
ORB-SLAM3 RGB-D as a per-tick odometry: a temporary map from the first frame of a session, in
mapping mode, of which only the motion between consecutive frames is used. The depth image is
``depth.depth_image``'s, the frame camera's height (the offline map is not touched).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from geometry import CAMERA_HEIGHT, Pose, between
from orbslam_nav import config
from orbslam_nav.depth import depth_image
from orbslam_nav.frames import Spawn


class OrbOdometry:
    def __init__(
        self,
        height: float = CAMERA_HEIGHT,
        open_system: Callable[[], object] | None = None,
        depth: Callable[[np.ndarray, float], np.ndarray] = depth_image,
    ) -> None:
        """``open_system``: a new RGB-D ``orbslam3_py.System`` (``config.open_system`` with no
        atlas, imported on the first ``reset``, so the bindings are not needed before)."""
        self.height, self.depth = height, depth
        self.open_system = open_system or (lambda: config.open_system({}))
        self.slam = None
        self.spawn = Spawn(np.eye(4))
        self.clock = 0.0
        self.last: tuple[Pose, int] | None = None
        """The previous tick's planar pose and map id, None unless it was OK."""

    def reset(self) -> None:
        """A new temporary map: the next frame is the first."""
        self.close()
        self.slam = self.open_system()
        self.clock = 0.0
        self.last = None

    def step(self, image: np.ndarray) -> Pose | None:
        """Feeds the BGR ``image`` and returns the motion ``(dx, dy, dyaw)`` since the previous
        one in the robot's frame, or None when ORB-SLAM3 is not OK on it, on the first OK frame
        (also the first after a loss, which may have relocalised) and when the map changed."""
        config.wait_idle(self.slam)
        self.slam.track_rgbd(image, self.depth(image, self.height), self.clock)
        self.clock += config.DT
        previous, self.last = self.last, None
        if self.slam.tracking_state() != "OK":
            return None
        tcw = np.array(self.slam.get_frame_pose(), float)
        if tcw.shape != (4, 4) or not np.isfinite(tcw).all():
            return None
        pose, map_id = self.spawn.pose(tcw), self.slam.current_map_id()
        self.last = pose, map_id
        if previous is None or previous[1] != map_id:
            return None
        return between(previous[0], pose)

    def close(self) -> None:
        if self.slam is not None:
            config.shutdown(self.slam)
            self.slam = None
