"""Actual-challenge GTSAM artifacts and reviewed route diagnostics."""

import numpy as np
import planner
from portable_assets import create_run as create_private_run
from portable_assets import load_agent as load_private_agent
from portable_assets import verify_profile

CHALLENGE_ID = "8869523a7415"
SHAPE = (312, 312)


def verify_reference():
    return verify_profile("actual_gtsam")


def create_run(label="actual_gtsam_manual"):
    return create_private_run("actual_gtsam", label)


def load_agent(data):
    return load_private_agent(data, "actual_gtsam")


def validate_diagnostics(agent, goal, ranking, path):
    """Reject stale uncertainty disclosures or a definitely invalid graph route."""
    if goal is None or path is None or not ranking:
        raise RuntimeError("Actual challenge goal or route is unavailable")
    selected = np.array([goal.x, goal.y, goal.yaw])
    if not np.isfinite(selected).all() or not np.allclose(
        selected, [6.36493438, 4.38717985, 3.00480235], atol=1e-4, rtol=0
    ):
        raise RuntimeError("Actual goal differs from reviewed offline evidence")
    alt = ranking[0]
    if not np.allclose(
        [alt.x, alt.y, alt.inliers, alt.layout],
        [4.67921799, 0.29791502, 69, 0.41112952],
        atol=1e-4,
        rtol=0,
    ):
        raise RuntimeError("Actual alternative-goal evidence changed")
    points = np.asarray(path.waypoints)
    ids = list(path.nodes)
    if len(points) != len(ids) + 2 or not np.isfinite(points).all():
        raise RuntimeError("Actual route structure invalid")
    grid = agent.store.grid
    high = grid.origin + np.asarray(grid.log_odds.shape[::-1]) * grid.res
    if ((points[:, :2] < grid.origin) | (points[:, :2] >= high)).any():
        raise RuntimeError("Actual route leaves map bounds")
    consecutive = {tuple(sorted(map(int, pair))) for pair in agent.planner.consecutive}
    verified = {tuple(sorted(map(int, pair))) for pair in agent.planner.links}
    hits = 0
    for i, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True)):
        attachment = i == 0 or i == len(points) - 2
        pair = None if attachment else tuple(sorted((ids[i - 1], ids[i])))
        if not attachment and pair not in consecutive and pair not in verified:
            raise RuntimeError("Actual route contains an unknown graph edge")
        occupied = planner.crosses_occupied(grid, a[:2], b[:2])
        if occupied and (attachment or pair not in consecutive):
            raise RuntimeError("Actual shortcut or attachment intersects occupied cells")
        hits += int(occupied)
    if hits != 40 or len(points) != 119 or not np.isclose(path.length, 14.438687738, atol=1e-4):
        raise RuntimeError("Actual route differs from reviewed intersection evidence")
    print(
        "Actual route: 119 waypoints, 40 occupied intersections on consecutive edges; "
        "all shortcuts and attachments clear. See challenge acknowledgment.",
        flush=True,
    )
