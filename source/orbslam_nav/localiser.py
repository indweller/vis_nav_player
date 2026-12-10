"""
Where is this frame? ORB-SLAM3 RGB-D on the atlas build_map.py wrote: in localisation mode, or
(``mapping``) in mapping mode, which also adds keyframes in memory (never saved) and, once lost,
keeps the loaded map and relocalises until it is found again (Tracking.NoNewMapOnLoss).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from geometry import CAMERA_HEIGHT, advance
from orbslam_nav import config
from orbslam_nav.build_map import atlas_path, map_path
from orbslam_nav.depth import depth_image
from orbslam_nav.frames import Spawn, origin

NOMINAL = {
    "FORWARD": {"dx": 0.03, "dy": 0.0, "dyaw": 0.0},
    "BACKWARD": {"dx": -0.03, "dy": 0.0, "dyaw": 0.0},
    "LEFT": {"dx": 0.0, "dy": 0.0, "dyaw": math.radians(3.4)},
    "RIGHT": {"dx": 0.0, "dy": 0.0, "dyaw": -math.radians(3.4)},
}
"""What a tick of each action moves the robot, in its own frame (a tick drives 0.03 m or turns
3.4 degrees)."""


class Localiser:
    """The atlas of ``data`` (<data>/orb_atlas.osa, <data>/orb_map.npz) in localisation mode.
    ``height`` is the camera's height above the floor, for the depth image."""

    def __init__(
        self,
        data: Path,
        height: float = CAMERA_HEIGHT,
        flags: dict | None = None,
        mapping: bool = False,
    ):
        with np.load(map_path(data)) as saved:
            self.spawn = Spawn(origin(saved["kf_time"], saved["kf_tcw"]))
        self.height = height
        flags = {**config.LOCALISE_FLAGS, **(flags or {})}
        if mapping:
            flags = {**flags, "Tracking.NoNewMapOnLoss": 1}
        self.slam = config.open_system(flags, load_atlas=atlas_path(data))
        if not mapping:
            self.slam.activate_localization_mode()
        self.depth: np.ndarray | None = None
        """The last frame's depth image."""
        self.tracked = 0
        """Points tracked in the last localised frame (needs Tracking.LogGeometry)."""
        self.clock = 0.0
        self.pose: tuple[float, float, float] | None = None
        """The last pose: localised, or held; None before the first localisation."""
        self.points = 0
        """Points tracked in the last frame (0 when it was not localised)."""
        self.state = "NO_IMAGES_YET"
        """ORB-SLAM3's tracking state after the last frame."""
        self.map_id = -1
        """The id of the map ORB-SLAM3 is in after the last frame."""
        self.reloc: dict | None = None
        """The relocalisation attempted on the last frame (``last_relocalization``: candidate
        keyframes and maps, inliers, accepted, the map it landed in), None if none was."""
        self._reloc_frame = -1

    def step(self, image: np.ndarray, action: str | None = None):
        """``(pose, ok)``: the planar pose ``(x, y, yaw)`` in the spawn frame of the BGR
        ``image``, and whether ORB-SLAM3 localised it. When it did not, the last pose advanced
        by ``action``'s nominal motion (None before the first localisation)."""
        config.wait_idle(self.slam)
        self.depth = depth_image(image, self.height)
        self.slam.track_rgbd(image, self.depth, self.clock)
        self.clock += config.DT
        self.state = self.slam.tracking_state()
        self.map_id = self.slam.current_map_id()
        attempt = self.slam.last_relocalization()
        self.reloc = attempt if attempt["frame"] != self._reloc_frame else None
        self._reloc_frame = attempt["frame"]
        if self.state == "OK":
            tcw = np.array(self.slam.get_frame_pose(), float)
            if tcw.shape == (4, 4) and np.isfinite(tcw).all():
                self.pose = self.spawn.pose(tcw)
                self.tracked = self.points = len(self.slam.tracking_geometry()["tracked"])
                return self.pose, True
        self.points = 0
        if self.pose is not None:
            self.pose = advance(self.pose, NOMINAL.get(action))
        return self.pose, False

    def close(self) -> None:
        config.shutdown(self.slam)
