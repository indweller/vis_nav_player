"""Small offline tests; no map reconstruction or external network."""

import json
from collections import namedtuple
from types import SimpleNamespace as NS

import cv2
import numpy as np
import offline_mapping as om
import pytest
from planner import Path


def raw_dataset(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    assert cv2.imwrite(str(source / "target.jpg"), np.zeros((240, 1280, 3), np.uint8))
    for i in range(3):
        route = source / f"traj_{i}"
        route.mkdir()
        assert cv2.imwrite(str(route / "0.jpg"), np.zeros((240, 320, 3), np.uint8))
        (route / "data_info.json").write_text(
            json.dumps([{"step": 0, "image": "0.jpg", "action": ["FORWARD"]}])
        )
    return source


def test_copy_is_independent_and_changed_input_is_rejected(tmp_path):
    source = raw_dataset(tmp_path)
    files, counts = om.dataset_files(source)
    work = tmp_path / "work"
    data = om.prepare(source, work, files, counts)
    assert counts == [1, 1, 1]
    assert (data / "target.jpg").stat().st_ino != (source / "target.jpg").stat().st_ino
    assert om.prepare(source, work, files, counts) == data
    (data / "target.jpg").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differs"):
        om.prepare(source, work, files, counts)


def test_incomplete_or_changed_cache_is_refused(tmp_path):
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    assert not om.validate_caches(data, work, "scipy", "source")
    (data / "map_graph.npz").write_bytes(b"map")
    with pytest.raises(RuntimeError, match="unverified"):
        om.validate_caches(data, work, "scipy", "source")
    (work / "cache_manifest.json").write_text(
        json.dumps(
            {
                "solver": "scipy",
                "source_fingerprint": "source",
                "files": {"map_graph.npz": "incorrect"},
            }
        )
    )
    with pytest.raises(RuntimeError, match="hash mismatch"):
        om.validate_caches(data, work, "scipy", "source")


def test_export_includes_figures_and_route(tmp_path):
    grid = NS(
        origin=np.array([-1.0, -1.0]),
        res=0.1,
        log_odds=np.zeros((20, 20)),
        occupied=lambda: np.zeros((20, 20), bool),
    )
    poses = [np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0]])]
    graph = NS(
        poses=poses[0],
        pairs=np.array([[0, 1]]),
        weights=np.array([0.3]),
        route=np.array([0, 0]),
        frame=np.array([0, 1]),
        consecutive=np.array([[0, 1]]),
        links=np.empty((0, 2), int),
        n=2,
    )
    agent = NS(store=NS(grid=grid, poses=poses), planner=graph, routes=[NS(frames=[1, 2])])
    Goal = namedtuple("Goal", "x y yaw")
    goal = Goal(0.2, 0.2, 0.0)
    path = Path(np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0]]), [1])
    om.export(agent, goal, [], path, tmp_path, True, {}, "scipy")
    assert json.loads((tmp_path / "planned_route.json").read_text())["graph_node_ids"] == [1]
    assert all(
        (tmp_path / name).is_file()
        for name in (
            "occupancy_map.png",
            "exploration_trajectories.png",
            "map_with_route.png",
            "place_graph.npz",
        )
    )


def test_graph_capture_preserves_loop_constraints(tmp_path):
    import mapping

    result = NS(
        variants={"graph": NS(poses=[np.array([[0.0, 0.0, 0.0]])])},
        dead_reckoned=[np.array([[0.0, 0.0, 0.0]])],
        candidates=1,
        closures=[mapping.Closure((0, 0), (1, 5), (0.1, 0.2, 0.3), 45, 30, True)],
        seconds={"optimise": 1.2},
        counts={"vo": 1},
    )
    om.save_graph(result, tmp_path)
    saved = json.loads((tmp_path / "pose_graph/constraints.json").read_text())
    assert saved["closures"][0]["accepted"] is True
    assert saved["closures"][0]["pose"] == [0.1, 0.2, 0.3]
    with np.load(tmp_path / "pose_graph/poses.npz") as z:
        assert np.array_equal(z["optimized_nodes_0"], result.variants["graph"].poses[0])
    with pytest.raises(FileExistsError):
        om.save_graph(result, tmp_path)


@pytest.mark.parametrize("solver", ["scipy", "gtsam"])
def test_new_build_and_reuse_orchestration_offline(tmp_path, monkeypatch, capsys, solver):
    import socket

    source = raw_dataset(tmp_path)
    before = om.digest(source / "target.jpg")
    (tmp_path / "source").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/floor_mask.npz").write_bytes(b"floor")
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/offline_mapping.py").write_text("")
    monkeypatch.setattr(om, "__file__", str(tmp_path / "tools/offline_mapping.py"))
    monkeypatch.setattr(om, "ROOT", tmp_path)
    import prepare_run

    monkeypatch.setattr(prepare_run, "verify_source", lambda *_: "verified-test-source")
    monkeypatch.setattr(
        om.subprocess, "check_output", lambda *_a, **_kw: "32dd7b3b409f62e59e8479fdd44d2a5c178c7036"
    )
    work = tmp_path / "results/workspace"
    first, second = work / "results/initial", work / "results/reuse"
    grid = NS(
        origin=np.array([-1.0, -1.0]),
        res=0.1,
        log_odds=np.zeros((20, 20)),
        occupied=lambda: np.zeros((20, 20), bool),
    )
    poses = [np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0]])]
    graph = NS(
        poses=poses[0],
        pairs=np.array([[0, 1]]),
        weights=np.array([0.3]),
        route=np.array([0, 0]),
        frame=np.array([0, 1]),
        consecutive=np.array([[0, 1]]),
        links=np.empty((0, 2), int),
        n=2,
        plan=lambda *_: Path(np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0]]), [1]),
    )
    result = NS(
        variants={"graph": NS(poses=poses)},
        dead_reckoned=poses,
        candidates=0,
        closures=[],
        seconds={},
        counts={},
    )
    calls = []

    def fake_build(*_args, **_kwargs):
        calls.append(_kwargs["solver"])
        with om.mapping.Timer().stage("optimise"):
            pass
        return result

    def fake_freeze(data, *, solver):
        om.mapping.build([], {}, None, variants=("graph",), solver=solver)
        np.savez(data / "map_graph.npz", marker=np.array([1]))

    def fake_agent(data, *, solver):
        if not (data / "map_graph.npz").exists():
            om.map_agent.frozen_map.freeze(data, solver=solver)
        return NS(
            store=NS(grid=grid, poses=poses, sift=NS(flush=lambda: None)),
            planner=graph,
            routes=[NS(frames=[1, 2])],
            camera=None,
            floor=None,
            timings={},
        )

    Goal = namedtuple("Goal", "x y yaw")
    monkeypatch.setattr(om.mapping, "build", fake_build)
    monkeypatch.setattr(om.map_agent.frozen_map, "freeze", fake_freeze)
    monkeypatch.setattr(om.map_agent, "MapAgent", fake_agent)
    monkeypatch.setattr(om.map_agent, "goal_views", lambda *_: [])
    monkeypatch.setattr(om, "find_goal", lambda *_a, **_kw: Goal(0.2, 0.2, 0.0))
    monkeypatch.setattr(socket.socket, "connect", lambda *_a, **_kw: pytest.fail("network"))

    def run(output):
        om.main(
            [
                "--data",
                str(source),
                "--workspace",
                str(work),
                "--output",
                str(output),
                "--solver",
                solver,
            ]
        )

    run(first)
    run(second)
    assert calls == [solver]
    assert not json.loads((first / "summary.json").read_text())["cache_reused"]
    assert json.loads((second / "summary.json").read_text())["cache_reused"]
    assert (work / "pose_graph/constraints.json").is_file()
    assert before == om.digest(source / "target.jpg")
    logged = capsys.readouterr().out
    assert "START map freeze and frame-level VLAD descriptors" in logged
    assert "START mapping: optimise" in logged
    assert "DONE mapping: optimise" in logged
    assert "Cached map reused: True" in logged


def test_verbose_solver_preserves_pose_graph_solution(capsys):
    from unittest.mock import patch

    import mapping

    initial = np.array([[0.0, 0.0, 0.0], [0.8, 0.1, 0.1], [2.2, -0.2, -0.1]])
    edges = np.array([[0, 1], [1, 2]])
    measured = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sigma = np.array([[0.1, 0.1], [0.1, 0.1]])
    anchors = np.array([0])
    anchor_poses = np.array([[0.0, 0.0, 0.0]])
    original = mapping.least_squares
    expected = mapping.optimise(initial, edges, measured, sigma, anchors, anchor_poses)
    with (
        om.Progress(heartbeat_s=60) as progress,
        patch.object(mapping, "least_squares", om.verbose_solver(original, progress)),
    ):
        got = mapping.optimise(initial, edges, measured, sigma, anchors, anchor_poses)
    np.testing.assert_array_equal(got, expected)
    captured = capsys.readouterr().out
    assert "least_squares solve 1" in captured
    assert "nfev=" in captured and "cost=" in captured
    assert "Total nfev" in captured or "Total" in captured


def test_progress_heartbeat_reports_active_stage(capsys):
    import time

    with om.Progress(heartbeat_s=0.01) as progress, progress.stage("slow stage"):
        time.sleep(0.04)
    logged = capsys.readouterr().out
    assert "START slow stage" in logged
    assert "RUNNING slow stage" in logged
    assert "DONE slow stage" in logged
