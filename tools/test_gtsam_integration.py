"""Offline tests of optional graph solver and cache provenance."""

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
import compare_reconstructions  # noqa: E402
import frozen_map  # noqa: E402
import mapping  # noqa: E402
import offline_mapping  # noqa: E402
from geometry import between  # noqa: E402


def example():
    truth = np.array([[0.0, 0.0, 0.4], [1.0, 0.2, 0.5], [1.8, 0.9, 0.8], [1.0, 1.3, 1.0]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
    measured = np.array([between(tuple(truth[i]), tuple(truth[j])) for i, j in edges])
    initial = truth + np.array(
        [[0.01, -0.01, 0.01], [0.08, -0.06, 0.04], [-0.08, 0.1, -0.05], [0.1, 0.1, 0.04]]
    )
    sigma = np.tile([0.1, 0.1], (len(edges), 1))
    return truth, initial, edges, measured, sigma, np.array([0]), truth[[0]]


@pytest.mark.parametrize("solver", ["scipy", "gtsam"])
def test_synthetic_graph(solver):
    import gtsam

    truth, initial, edges, measured, sigma, anchors, poses = example()
    # GTSAM's measurement direction equals the mapper's between() convention.
    p, q = (gtsam.Pose2(*truth[i]) for i in (0, 2))
    b = p.between(q)
    assert np.allclose([b.x(), b.y(), b.theta()], between(tuple(truth[0]), tuple(truth[2])))
    out = mapping.SOLVERS[solver](initial, edges, measured, sigma, anchors, poses)
    assert out.shape == truth.shape and np.isfinite(out).all()
    assert np.linalg.norm(out - truth) < np.linalg.norm(initial - truth) * 0.1
    assert np.linalg.norm(out[0] - truth[0]) < 1e-3


def test_missing_gtsam_fails_without_fallback():
    original = builtins.__import__

    def no_gtsam(name, *a, **kw):
        if name == "gtsam":
            raise ImportError("simulated")
        return original(name, *a, **kw)

    _, initial, edges, measured, sigma, anchors, poses = example()
    with (
        patch("builtins.__import__", side_effect=no_gtsam),
        pytest.raises(RuntimeError, match="GTSAM is unavailable"),
    ):
        mapping.optimise_gtsam(initial, edges, measured, sigma, anchors, poses)


def test_frozen_solver_mismatch(tmp_path):
    p = tmp_path / "map.npz"
    np.savez(p, solver="scipy")
    with pytest.raises(ValueError, match="differs"):
        frozen_map.load(p, [], None, solver="gtsam")
    np.savez(p, x=1)
    with pytest.raises(ValueError, match="provenance"):
        frozen_map.load(p, [], None, solver="gtsam")


def test_manifest_mixing_and_unverified_rejected(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "map_graph.npz").write_bytes(b"fixture")
    manifest = tmp_path / "cache_manifest.json"
    manifest.write_text('{"map_graph.npz":"old"}')
    with pytest.raises(RuntimeError, match="provenance"):
        offline_mapping.validate_caches(data, tmp_path, "gtsam", "hash")
    manifest.write_text('{"solver":"scipy","source_fingerprint":"hash","files":{}}')
    with pytest.raises(RuntimeError, match="provenance"):
        offline_mapping.validate_caches(data, tmp_path, "gtsam", "hash")


def test_solver_selection_propagates_to_graph(monkeypatch):
    seen = []

    def fake(initial, edges, measured, sigma, anchors, anchor_poses):
        seen.append((len(initial), len(edges), anchors.tolist()))
        return initial

    monkeypatch.setitem(mapping.SOLVERS, "gtsam", fake)
    poses = np.zeros((6, 3))
    poses[5, 0] = 1
    tracked = SimpleNamespace(nodes=[None, None], poses=poses)
    result = mapping.solve([tracked], [(0.0, 0.0, 0.0)], [], solver="gtsam")
    assert seen == [(2, 1, [0])]
    assert np.array_equal(result[0], poses[:: mapping.NODE_EVERY])


def test_comparison_uses_real_occupancy_threshold(tmp_path):
    import json

    for name, values in (("a", [[0.0, 1.0], [2.0, 3.0]]), ("b", [[0.0, 2.0], [2.0, 0.0]])):
        d = tmp_path / name
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"solver": name}))
        (d / "goal_pose.json").write_text(json.dumps({"x": 0.0, "y": 0.0, "yaw": 0.0}))
        (d / "planned_route.json").write_text("null")
        np.savez(d / "place_graph.npz", poses=np.zeros((2, 3)), pairs=np.array([[0, 1]]))
        np.savez(d / "occupancy_grid.npz", log_odds=values, origin=[0.0, 0.0], res=1.0)
        np.savez(d / "exploration_trajectories.npz", route_0=np.zeros((2, 3)))
    report = compare_reconstructions.compare(tmp_path / "a", tmp_path / "b")
    assert report["grid_overlap"]["a_occupied"] == 2
    assert report["grid_overlap"]["b_occupied"] == 2
    assert report["grid_overlap"]["intersection"] == 1
