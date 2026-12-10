"""Selection, provenance and no-network gates for GTSAM hosted preparation."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest


def test_changed_provenance_blocks_copy(monkeypatch):
    import portable_assets

    monkeypatch.setattr(portable_assets, "verify_source", lambda *_: "verified")
    monkeypatch.setattr(portable_assets, "digest", lambda *_: "changed")
    with pytest.raises(RuntimeError, match="inventory fingerprint"):
        portable_assets.verify_profile("practice_gtsam")


def test_gtsam_preflight_failure_never_enters_hosted(monkeypatch):
    import launch

    seen = []
    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: True))
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)

    def reject(*_a, **_kw):
        raise RuntimeError("GTSAM preflight failed")

    monkeypatch.setattr(launch, "offline_check", reject)
    monkeypatch.setattr(launch, "hosted", lambda *_a, **_kw: seen.append("hosted"))
    with pytest.raises(RuntimeError, match="preflight failed"):
        launch.main(["--viewer", "--map", "gtsam"])
    assert not seen


def test_gtsam_hosted_rejects_unprepared_private_map(monkeypatch):
    import launch

    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: True))
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    monkeypatch.setattr("vis_nav_sdk.session.check_decoder", lambda: None)
    with pytest.raises(RuntimeError, match="successful private offline preflight"):
        launch.hosted("gtsam")


def test_gtsam_hosted_rejects_dummy_viewer(monkeypatch):
    import launch

    monkeypatch.setattr(launch.sys, "stdin", NS(isatty=lambda: True))
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with pytest.raises(SystemExit, match="dummy SDL"):
        launch.hosted("gtsam")


def test_missing_or_incomplete_links_never_regenerate(tmp_path):
    import portable_assets as gtsam_run

    graph = NS(row=np.array([2, 7]))
    links = np.array([[0, 1]])
    path = tmp_path / "links.npz"
    with pytest.raises(RuntimeError, match="Missing visual-link"):
        gtsam_run.verify_links(graph, links, path)
    np.savez(path, pairs=np.array([[2, 7]]), fingerprint="incorrect")
    with pytest.raises(RuntimeError, match="fingerprint"):
        gtsam_run.verify_links(graph, links, path)
    np.savez(
        path,
        pairs=np.array([[1, 2]]),
        fingerprint=gtsam_run.caches.fingerprint(gtsam_run.caches.LINKS),
    )
    with pytest.raises(RuntimeError, match="Incomplete visual links"):
        gtsam_run.verify_links(graph, links, path)
    np.savez(
        path,
        pairs=np.array([[2, 7]]),
        fingerprint=gtsam_run.caches.fingerprint(gtsam_run.caches.LINKS),
    )
    gtsam_run.verify_links(graph, links, path)


def test_scipy_map_cannot_be_used_for_gtsam(monkeypatch, tmp_path):
    import portable_assets

    fake = NS(store=NS(grid=NS(log_odds=np.zeros((318, 318)))))
    monkeypatch.setattr(portable_assets.map_agent, "MapAgent", lambda *_a, **_kw: fake)
    with pytest.raises(RuntimeError, match="Wrong map selected"):
        portable_assets.load_agent(tmp_path, "practice_gtsam")


def test_analyzer_selects_only_latest_gtsam(monkeypatch, tmp_path):
    import analyze

    script = tmp_path / "tools/hosted_manual/analyze.py"
    script.parent.mkdir(parents=True)
    script.touch()
    base = tmp_path / "results/41x41_hosted_development_runs/runs"
    for name, kind in [("recovery_manual_999", "scipy"), ("recovery_gtsam_manual_001", "gtsam")]:
        run = base / name
        run.mkdir(parents=True)
        (run / "run_manifest.json").write_text(json.dumps({"map": kind}))
        (run / "events.jsonl").write_text(
            json.dumps({"event": "observation", "returned_action": "CHECKIN", "repeat": 1}) + "\n"
        )
    monkeypatch.setattr(analyze, "__file__", str(script))
    analyze.main(["--latest", "--map", "gtsam"])
    reports = list((base / "recovery_gtsam_manual_001" / "analysis").glob("*/summary.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())["map"] == "gtsam"
    assert not (base / "recovery_manual_999" / "analysis").exists()


def test_analyzer_plots_plans_and_estimated_travel(tmp_path):
    import analyze

    data = tmp_path / "data"
    data.mkdir()
    np.savez(data / "map_graph.npz", log_odds=np.zeros((10, 10)), origin=[0.0, 0.0], res=0.1)
    events = [
        {
            "event": "observation",
            "index": 0,
            "monotonic_s": 10.0,
            "returned_action": "FORWARD",
            "repeat": 1,
            "estimated_pose_xyyaw_rad": [0.0, 0.0, 0.0],
            "path": [[0.0, 0.0, 0.0], [0.3, 0.3, 0.0]],
            "act_ms": 5.0,
        },
        {
            "event": "observation",
            "index": 1,
            "monotonic_s": 12.0,
            "returned_action": "CHECKIN",
            "repeat": 1,
            "estimated_pose_xyyaw_rad": [0.2, 0.2, 0.0],
            "act_ms": 7.0,
        },
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    (tmp_path / "run_manifest.json").write_text('{"map":"gtsam"}')
    figure = tmp_path / "trajectory.png"
    assert analyze.trajectory_figure(tmp_path, figure) == str(figure)
    assert figure.is_file() and figure.stat().st_size > 0
    summary = analyze.analyze(tmp_path)
    assert summary["observation_duration_s"] == 2.0
    assert summary["act_ms_median"] == 6.0
