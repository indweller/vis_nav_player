"""OrbOdometry's None cases, with a scripted stand-in for the ORB-SLAM3 system."""

import numpy as np
from orbslam_nav.odometry import OrbOdometry


class FakeSlam:
    """Answers a script of ``(state, map id, metres ahead)`` a frame."""

    def __init__(self, script) -> None:
        self.script, self.i = iter(script), -1
        self.state, self.map_id, self.ahead = "", 0, 0.0
        self.shut = False

    def is_local_mapping_idle(self) -> bool:
        return True

    def track_rgbd(self, image, depth, timestamp) -> None:
        self.state, self.map_id, self.ahead = next(self.script)

    def tracking_state(self) -> str:
        return self.state

    def current_map_id(self) -> int:
        return self.map_id

    def get_frame_pose(self) -> np.ndarray:
        tcw = np.eye(4)
        tcw[2, 3] = -self.ahead  # the camera is ``ahead`` along the world z axis
        return tcw

    def shutdown(self) -> None:
        self.shut = True


def run(script) -> list:
    odometry = OrbOdometry(
        open_system=lambda: FakeSlam(script), depth=lambda image, height: np.zeros((2, 2))
    )
    odometry.reset()
    image = np.zeros((2, 2, 3), np.uint8)
    return [odometry.step(image) for _ in script]


def test_none_on_the_first_ok_frame_then_the_motion() -> None:
    out = run([("OK", 0, 0.0), ("OK", 0, 0.03), ("OK", 0, 0.05)])
    assert out[0] is None
    assert np.allclose(out[1], (0.03, 0.0, 0.0)) and np.allclose(out[2], (0.02, 0.0, 0.0))


def test_none_when_not_ok_and_on_the_first_ok_frame_after() -> None:
    out = run(
        [
            ("OK", 0, 0.0),
            ("OK", 0, 0.03),
            ("RECENTLY_LOST", 0, 0.0),
            ("OK", 0, 0.1),  # may have relocalised: no step from the lost frame
            ("OK", 0, 0.13),
        ]
    )
    assert out[1] is not None and out[2] is None and out[3] is None
    assert np.allclose(out[4], (0.03, 0.0, 0.0))


def test_none_after_a_map_change() -> None:
    out = run([("OK", 0, 0.0), ("OK", 0, 0.03), ("OK", 1, 5.0), ("OK", 1, 5.03)])
    assert out[1] is not None and out[2] is None
    assert np.allclose(out[3], (0.03, 0.0, 0.0))


def test_reset_starts_a_new_map_and_closes_the_old() -> None:
    systems = []

    def open_system():
        systems.append(FakeSlam([("OK", 0, 0.0), ("OK", 0, 0.03)]))
        return systems[-1]

    odometry = OrbOdometry(open_system=open_system, depth=lambda image, height: np.zeros((2, 2)))
    image = np.zeros((2, 2, 3), np.uint8)
    odometry.reset()
    assert odometry.step(image) is None and odometry.step(image) is not None
    odometry.reset()
    assert systems[0].shut and len(systems) == 2
    assert odometry.step(image) is None  # the first frame of the new map


def test_gate_refuses_a_jump_and_passes_the_nominal_step() -> None:
    from localiser import orb_gate

    forward = (0.03, 0.0, 0.0)
    assert orb_gate((0.03, 0.001, 0.0), forward) and orb_gate((0.07, 0.0, 0.1), forward)
    assert not orb_gate((0.09, 0.0, 0.0), forward)  # over 2 x 0.03 + 0.02
    assert not orb_gate((0.03, 0.0, 0.2), forward)  # over 10 degrees
    assert not orb_gate((0.03, 0.0, 0.2), (0.0, 0.0, 0.06)) and orb_gate((0, 0, 0.2), (0, 0, 0.06))
