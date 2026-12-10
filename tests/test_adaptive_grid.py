"""Adaptive map bounds and strict frozen-cache compatibility."""

from types import SimpleNamespace

import caches
import frozen_map
import geometry
import mapping
import numpy as np
import pytest


def test_adaptive_map_covers_poses_and_transformed_observations():
    dead = np.zeros((6, 3))
    dead[5, 0] = 8.0
    nodes = [SimpleNamespace(local=np.array([[0.5, 0.0], [np.nan, np.nan]])) for _ in range(2)]
    tracked = [SimpleNamespace(poses=dead, nodes=nodes)]
    grid = mapping.make_grid(tracked, [dead[:: mapping.NODE_EVERY]])
    assert grid.geometry_extent == pytest.approx(8.5)
    assert grid.origin == pytest.approx([-8.75, -8.75])
    assert grid.log_odds.shape == (350, 350)
    assert grid.cells(np.array([[8.5, 0.0], [8.0, 0.0]]))[2].all()
    assert np.isfinite(grid.likelihood_field().values).all()


def test_fresh_mapping_freeze_and_load_use_adaptive_grid(tmp_path, monkeypatch):
    dead = np.zeros((6, 3))
    dead[5, 0] = 8.0
    wall = np.array([[0.5, 0.0]])
    view = geometry.WallView(np.empty((0, 2)), None, np.empty((0, 2)), wall)
    tracked = mapping.Tracked(dead, [mapping.Node(view, wall), mapping.Node(view, wall)], {})
    images = [np.zeros((240, 320, 3), np.uint8) for _ in range(6)]
    routes = [mapping.Route(images, [None] * len(images))]
    monkeypatch.setattr(mapping, "calibrate", lambda *args: {})
    monkeypatch.setattr(mapping, "odometry", lambda *args, **kwargs: tracked)
    monkeypatch.setattr(
        mapping, "find_closures", lambda *args: ([], 0, np.zeros((2, 128), np.float32))
    )
    monkeypatch.setattr(mapping, "solve_rounds", lambda *args, **kwargs: ([dead[::5]], []))
    floor = geometry.FloorMask()
    path = tmp_path / "map_graph.npz"
    frozen_map.freeze(routes, dict(geometry.CAMERA), floor, path)
    store = frozen_map.load(path, routes, floor)
    assert store.grid.geometry_extent == pytest.approx(8.5)
    assert store.grid.cells(np.array([[8.5, 0.0]]))[2].all()
    assert store.grid.likelihood_field().values.shape == store.grid.log_odds.shape
    np.testing.assert_array_equal(store.poses[0], dead)


def fields():
    floor = geometry.FloorMask()
    grid = geometry.OccupancyMap.adaptive(8.5)
    return (
        floor,
        grid,
        {
            "log_odds": grid.log_odds,
            "origin": grid.origin,
            "res": grid.res,
            **frozen_map.grid_cache_fields(grid, floor),
        },
    )


@pytest.mark.parametrize(
    "field",
    [
        "bounds_policy",
        "bounds_margin",
        "bounds_extent",
        "origin",
        "res",
        "log_odds",
        "bounds_fingerprint",
        "fingerprint",
    ],
)
def test_adaptive_cache_rejects_incompatible_metadata(tmp_path, field):
    floor, _, data = fields()
    changes = {
        "bounds_policy": "different",
        "bounds_margin": 0.5,
        "bounds_extent": 9.0,
        "origin": np.array([-9.0, -9.0]),
        "res": 0.1,
        "log_odds": np.zeros((20, 20)),
        "bounds_fingerprint": "bad",
        "fingerprint": "bad",
    }
    data[field] = changes[field]
    path = tmp_path / "bad.npz"
    np.savez(path, **data)
    with np.load(path) as archive, pytest.raises(ValueError):
        frozen_map.validate_grid_cache(archive, floor)


def test_adaptive_cache_validates_and_rejects_legacy(tmp_path, monkeypatch):
    floor, grid, data = fields()
    path = tmp_path / "map.npz"
    np.savez(path, **data)
    with np.load(path) as archive:
        frozen_map.validate_grid_cache(archive, floor)
    previous = caches.fingerprint(caches.MAP, floor)
    motion_before = caches.fingerprint(caches.MOTION, floor)
    links_before = caches.fingerprint(caches.LINKS)
    monkeypatch.setattr(geometry, "MAP_BOUNDS_MARGIN", 0.5)
    assert caches.fingerprint(caches.MAP, floor) != previous
    assert caches.fingerprint(caches.MOTION, floor) == motion_before
    assert caches.fingerprint(caches.LINKS) == links_before
    with np.load(path) as archive, pytest.raises(ValueError):
        frozen_map.validate_grid_cache(archive, floor)
    np.savez(path, log_odds=grid.log_odds, origin=grid.origin, res=grid.res)
    with np.load(path) as archive, pytest.raises(ValueError, match="metadata missing"):
        frozen_map.validate_grid_cache(archive, floor)
    with pytest.raises(ValueError, match="metadata missing"):
        frozen_map.load(path, [], floor)


def test_adaptive_cache_rejects_poses_beyond_recorded_extent(tmp_path):
    floor, _, data = fields()
    data.update(routes=1, poses_0=np.array([[8.6, 0.0, 0.0]]))
    path = tmp_path / "map.npz"
    np.savez(path, **data)
    with np.load(path) as archive, pytest.raises(ValueError, match="poses exceed"):
        frozen_map.validate_grid_cache(archive, floor)
