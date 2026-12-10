"""Manual Recovery C practice launcher; --offline-check never contacts the server."""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools/recovery_checkpoint"))


def offline_check(map_variant="scipy", *, label="gtsam_preflight", challenge="practice"):
    if challenge == "actual" and map_variant != "gtsam":
        raise RuntimeError("Actual challenge requires its GTSAM map")
    import frozen_map
    import geometry
    import numpy as np
    from prepare_run import verify_source

    head = verify_source(ROOT, "recovery")
    if map_variant == "scipy":
        from portable_assets import verify_profile

        _, _, _, assets = verify_profile("practice_scipy")
        path = assets / "map_graph.npz"
        floor = geometry.FloorMask.load(ROOT / "data/floor_mask.npz")
        with np.load(path) as data:
            frozen_map.validate_grid_cache(data, floor)
            if data["log_odds"].shape != (318, 318):
                raise RuntimeError("Unexpected cache geometry")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        (
            str(ROOT / "source"),
            str(ROOT / "tools/hosted_manual"),
            str(ROOT / "tools/recovery_checkpoint"),
        )
    )
    checks = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tools/hosted_manual"]
    if challenge == "actual":
        checks += [
            "tests/test_map_agent.py",
            "tests/test_navigation.py",
            "tests/test_planning.py",
            "-k",
            "not test_reaches_checkin and not test_test_local_never_reaches_the_session",
        ]
    result = subprocess.run(
        checks,
        cwd=ROOT,
        env=env,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    if map_variant == "gtsam":
        import map_agent
        from goal import find_goal

        if challenge == "actual":
            from actual_run import create_run, load_agent, validate_diagnostics
        else:
            from gtsam_run import create_run, load_agent

        os.chdir(ROOT)
        with mock.patch(
            "socket.socket.connect",
            side_effect=RuntimeError("Network disabled during offline preflight"),
        ):
            run, private_data = create_run(label=label)
            agent = load_agent(private_data)
            ranking = []
            found = find_goal(
                map_agent.goal_views(private_data),
                agent.store,
                agent.camera,
                agent.floor,
                ranking=ranking,
                photographed=True,
            )
            route = (
                None
                if found is None
                else agent.planner.plan((0.0, 0.0, 0.0), (found.x, found.y, found.yaw))
            )
            if challenge == "actual":
                validate_diagnostics(agent, found, ranking, route)
        if found is None or route is None:
            raise RuntimeError("GTSAM goal or route not found; hosted launch blocked")
        print(
            f"GTSAM offline goal: {found}; route: {route.length:.3f} m; private run: {run}",
            flush=True,
        )
        print(f"Offline checks passed at {head}; no network session was started.", flush=True)
        return run, private_data, agent
    print(f"Offline checks passed at {head}; no network session was started.")


def confirm_unknown():
    print("WARNING: the server did not establish whether attempts are unlimited.", flush=True)
    return (
        input(
            "Type YES to accept the unknown attempt policy, or anything else to decline: "
        ).strip()
        == "YES"
    )


def acknowledge_actual():
    return (
        input("Type ACK 8869523a7415 to acknowledge the map uncertainties: ").strip()
        == "ACK 8869523a7415"
    )


def approve_actual():
    return (
        input("Type START 8869523a7415 to approve reserving this restricted attempt: ").strip()
        == "START 8869523a7415"
    )


def hosted(map_variant="scipy", *, prepared=None, challenge="practice"):
    # No server call or data copy before the interactive-terminal check.
    if not sys.stdin.isatty():
        raise SystemExit(
            "An interactive terminal is required for hosted confirmation and controls."
        )
    if map_variant == "gtsam" and os.environ.get("SDL_VIDEODRIVER", "").lower() == "dummy":
        raise SystemExit("The dummy SDL video driver cannot show an interactive hosted viewer.")
    if challenge == "actual" and (map_variant != "gtsam" or prepared is None):
        raise RuntimeError("Actual challenge requires verified actual GTSAM data")
    import cli
    import map_agent
    import vis_nav_sdk
    import vis_nav_sdk.rest as rest
    from dashboard import Dashboard
    from display import RestartableDisplay
    from hosted_support import EventWriter
    from isolated_viewer import IsolatedViewer
    from managed_agent import ManagedAgent
    from prepare_run import create_run
    from recording import RecordingAgent
    from safety import ACTUAL_CHALLENGE_ID, CHALLENGE_ID, SERVER, Operator, guarded_client
    from vis_nav_sdk.session import check_decoder

    os.chdir(ROOT)
    check_decoder()
    if map_variant == "gtsam":
        if prepared is None:
            raise RuntimeError("GTSAM launch requires a successful private offline preflight")
        directory, data, agent = prepared
        if challenge == "actual":
            import json

            metadata = json.loads((directory / "run_manifest.json").read_text())
            if (
                metadata.get("challenge_id") != ACTUAL_CHALLENGE_ID
                or metadata.get("challenge") != "actual"
                or metadata.get("map") != "gtsam"
                or data.resolve() != (directory / "data").resolve()
                or agent.store.grid.log_odds.shape != (312, 312)
            ):
                raise RuntimeError("Actual challenge and private map provenance mismatch")
    else:
        directory, data = create_run(ROOT, "recovery", label="manual")
    print(f"Private run directory: {directory}", flush=True)
    if map_variant == "scipy":
        with mock.patch.dict(os.environ, {"VIS_NAV_OFFLINE_EXPERIMENT": "1"}):
            agent = map_agent.MapAgent(data)
    display = RestartableDisplay()
    official = IsolatedViewer()
    writer = EventWriter(directory)
    observed = None
    try:
        if not display.restart():
            raise RuntimeError("Could not start local viewer")
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not display.poll().fresh:
            time.sleep(0.02)
        if not display.poll().fresh:
            raise RuntimeError("Local viewer failed before reservation")
        official.open()
        exploration = [poses.copy() for poses in agent.store.poses]
        dashboard = Dashboard(display, agent.store.grid, exploration)
        if challenge == "actual":
            from actual_guard import ActualManagedAgent, ActualRecordingAgent

            writer.start()
            writer.offer({"event": "logger_ready", "challenge_id": ACTUAL_CHALLENGE_ID})
            logger_deadline = time.monotonic() + 5
            while writer.events < 1 and not writer.errors and time.monotonic() < logger_deadline:
                time.sleep(0.02)
            if writer.events < 1 or writer.errors or writer.dropped or not writer.thread.is_alive():
                raise RuntimeError("Actual challenge logger failed before reservation")
            operator = Operator(display, challenge_id=ACTUAL_CHALLENGE_ID)
            managed = ActualManagedAgent(agent, display, dashboard, operator, writer)
        else:
            operator = Operator(display)
            managed = ManagedAgent(agent, display, dashboard, operator)
        observed = (
            ActualRecordingAgent(managed, writer)
            if challenge == "actual"
            else RecordingAgent(managed, writer)
        )
        cli.load_dotenv(ROOT / ".env")
        print(
            f"One {challenge} session; official and local displays show the same observations.",
            flush=True,
        )
        if challenge == "actual":
            from actual_guard import guarded_actual_client

            guard = guarded_actual_client(rest.Client, operator, acknowledge_actual, approve_actual)
            challenge_id = ACTUAL_CHALLENGE_ID
        else:
            guard = (
                guarded_client(rest.Client, operator, confirm_unknown, require_identity=True)
                if map_variant == "gtsam"
                else guarded_client(rest.Client, operator, confirm_unknown)
            )
            challenge_id = CHALLENGE_ID
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(rest, "Client", guard))
            if challenge == "actual":
                import vis_nav_sdk.agent as sdk_agent

                original_version_check = sdk_agent._require_current

                def no_automatic_update(ui, updates, *, ask, wait=3.5):
                    return original_version_check(ui, updates, ask=False, wait=wait)

                stack.enter_context(
                    mock.patch.object(sdk_agent, "_require_current", no_automatic_update)
                )
            result = vis_nav_sdk.run(
                observed,
                challenge_id,
                server=SERVER,
                viewer=official,
                fps=0,
                check=True,
                confirm=True,
                browser=False,
            )
        print(f"SDK result: {result}", flush=True)
        if operator.abort_requested:
            print(
                "SDK abort was requested. The server outcome is not independently confirmed.",
                flush=True,
            )
    finally:
        display.close()
        official.close()
        if observed is None or (
            challenge == "actual" and writer.thread is not None and writer.thread.is_alive()
        ):
            with contextlib.suppress(Exception):
                writer.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline-check", action="store_true")
    mode.add_argument("--viewer", action="store_true", help="manually launch both hosted viewers")
    parser.add_argument("--map", choices=("scipy", "gtsam"), default="scipy")
    parser.add_argument("--challenge", choices=("practice", "actual"), default="practice")
    args = parser.parse_args(argv)
    if args.challenge == "actual" and args.map != "gtsam":
        parser.error("actual challenge requires explicit --map gtsam")
    if args.offline_check:
        if args.map == "gtsam":
            if args.challenge == "actual":
                offline_check("gtsam", label="actual_gtsam_preflight", challenge="actual")
            else:
                offline_check("gtsam")
        else:
            offline_check()
    else:
        if not sys.stdin.isatty():
            raise SystemExit(
                "An interactive terminal is required for hosted confirmation and controls."
            )
        if args.map == "gtsam" and os.environ.get("SDL_VIDEODRIVER", "").lower() == "dummy":
            raise SystemExit("The dummy SDL video driver cannot show an interactive hosted viewer.")
        # Keep the hosted entry point gated by the offline integration and safety suite.
        if args.map == "gtsam":
            if args.challenge == "actual":
                prepared = offline_check("gtsam", label="actual_gtsam_manual", challenge="actual")
                hosted("gtsam", prepared=prepared, challenge="actual")
            else:
                prepared = offline_check("gtsam", label="gtsam_manual")
                hosted("gtsam", prepared=prepared)
        else:
            offline_check()
            hosted()


if __name__ == "__main__":
    main()
