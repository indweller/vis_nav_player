"""
True revisits of the recording's routes against what the atlas links: keyframe pairs more than
MIN_FRAMES frames apart (in time, over the routes fed back to back) within MAX_M and MAX_DEG of
each other in truth (poses.json), and whether the atlas already shares map points between them
or has a covisibility or loop edge. Per route pair.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from orbslam_nav.build_map import frame_of, route_dirs
from scipy.spatial import cKDTree

MIN_FRAMES = 200
MAX_M, MAX_DEG = 0.2, 30.0
KINDS = ("shares points", "covisibility edge", "loop edge", "any link")


def truth(data: Path) -> list[np.ndarray]:
    return [np.array(json.loads((d / "poses.json").read_text())) for d in route_dirs(data)]


def revisit_pairs(data: Path, ids: np.ndarray, times: np.ndarray) -> dict:
    """The true revisit pairs of the keyframes ``ids`` (timestamps ``times``): ``a`` the later,
    ``b`` the earlier keyframe id, and the route of each."""
    poses = truth(data)
    lengths = np.array([len(p) for p in poses])
    route, frame = frame_of(times, lengths)
    world = np.array([poses[r][f] for r, f in zip(route, frame, strict=True)])
    index = np.rint(times / (1 / 30)).astype(int)
    pairs = cKDTree(world[:, :2]).query_pairs(MAX_M, output_type="ndarray")
    a, b = pairs[:, 0], pairs[:, 1]
    yaw = np.abs((np.degrees(world[a, 2] - world[b, 2]) + 180.0) % 360.0 - 180.0)
    keep = (np.abs(index[a] - index[b]) > MIN_FRAMES) & (yaw <= MAX_DEG)
    a, b = a[keep], b[keep]
    later = index[a] > index[b]
    a, b = np.where(later, a, b), np.where(later, b, a)
    return {"a": ids[a], "b": ids[b], "route_a": route[a], "route_b": route[b]}


def links(slam, pairs: dict) -> np.ndarray:
    """``(n, 4)`` booleans per pair: KINDS."""
    _, _, covisible, loops = slam.get_graph()
    edges = {(int(x), int(y)) for x, y, _ in covisible}
    loop_edges = {(int(x), int(y)) for x, y in loops}
    ordered = [
        (min(x, y), max(x, y))
        for x, y in zip(pairs["a"].tolist(), pairs["b"].tolist(), strict=True)
    ]
    shares = np.array(slam.shared_points(pairs["a"], pairs["b"])) > 0
    cov = np.array([p in edges for p in ordered])
    loop = np.array([p in loop_edges for p in ordered])
    return np.column_stack([shares, cov, loop, shares | cov | loop])


def table(label: str, pairs: dict, flags: np.ndarray) -> str:
    out = [f"{label}: {len(pairs['a'])} true revisit pairs of keyframes"]
    out.append(f"  {'route pair':<12}{'n':>7}" + "".join(f"{k:>20}" for k in KINDS))
    low, high = (
        np.minimum(pairs["route_a"], pairs["route_b"]),
        np.maximum(pairs["route_a"], pairs["route_b"]),
    )
    groups = [("all", np.ones(len(low), bool))] + [
        (f"{lo}-{hi}", (low == lo) & (high == hi))
        for lo, hi in sorted({(int(x), int(y)) for x, y in zip(low, high, strict=True)})
    ]
    for name, mask in groups:
        if not mask.any():
            continue
        cells = "".join(
            f"{flags[mask, k].sum():>9}{flags[mask, k].mean():>11.1%}" for k in range(4)
        )
        out.append(f"  {name:<12}{mask.sum():>7}{cells}")
    return "\n".join(out)
