"""The priors of the constrained bundle adjustment: FORWARD runs and the odometry edges."""

import json
import math
from pathlib import Path

import numpy as np
from orbslam_nav.constrained_ba import SIGMA_FLOOR, forward_runs, odometry_edges

MOTION = {
    "FORWARD": {"dx": 0.03, "dy": 0.0, "dyaw": 0.0, "std": [0.01, 0.01, 0.004]},
    "BACKWARD": {"dx": -0.03, "dy": 0.0, "dyaw": 0.0, "std": [0.01, 0.01, 0.004]},
    "LEFT": {"dx": 0.0, "dy": 0.0, "dyaw": 0.05, "std": [0.0, 0.01, 0.02]},
    "RIGHT": {"dx": 0.0, "dy": 0.0, "dyaw": -0.05, "std": [0.0, 0.01, 0.02]},
}


def recording(root: Path, actions: list[str]) -> Path:
    route = root / "traj_0"
    route.mkdir(parents=True)
    records = [{"step": i, "image": f"{i}.jpg", "action": [a]} for i, a in enumerate(actions)]
    (route / "data_info.json").write_text(json.dumps(records))
    (root / "motion.json").write_text(json.dumps({**MOTION, "fingerprint": "x"}))
    return root


def test_forward_runs_need_forward_neighbours(tmp_path: Path) -> None:
    actions = ["FORWARD"] * 10 + ["LEFT"] + ["FORWARD"] * 4
    (run,) = forward_runs(recording(tmp_path, actions), 1)
    assert run.tolist() == [False] * 3 + [True] * 4 + [False] * 7 + [False]


def test_odometry_sums_the_ticks_between_keyframes(tmp_path: Path) -> None:
    actions = ["FORWARD", "FORWARD", "LEFT", "FORWARD", "IDLE", "FORWARD", "FORWARD"]
    data = recording(tmp_path, actions)
    time = np.array([0.0, 1.0, 2.0])
    frame = np.array([0, 3, 6])
    a, b, z, sigma = odometry_edges(data, np.zeros(3, int), frame, time)
    assert a.tolist() == [0.0, 1.0] and b.tolist() == [1.0, 2.0]
    # frames 1..3: FORWARD, LEFT, FORWARD: 3 cm ahead, turn 0.05 rad, 3 cm along the new heading
    assert np.allclose(z[0], [0.03 + 0.03 * math.cos(0.05), 0.03 * math.sin(0.05), 0.05])
    assert np.allclose(sigma[0], np.sqrt([2 * 0.01**2, 3 * 0.01**2, 2 * 0.004**2 + 0.02**2]))
    # frames 4..6: IDLE adds nothing, then two FORWARD
    assert np.allclose(z[1], [0.06, 0.0, 0.0])
    assert np.allclose(sigma[1], np.sqrt([2 * 0.01**2, 2 * 0.01**2, 2 * 0.004**2]))


def test_odometry_has_a_floor_and_skips_routes_apart(tmp_path: Path) -> None:
    data = recording(tmp_path, ["LEFT"] * 4)
    a, _, _, sigma = odometry_edges(data, np.array([0, 0, 1]), np.array([0, 3, 0]), np.arange(3.0))
    assert a.tolist() == [0.0]
    assert sigma[0, 0] == SIGMA_FLOOR[0]
