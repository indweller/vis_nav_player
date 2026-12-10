"""Manual, fail-closed development launcher; no hosted calls during --offline-check."""

import argparse
import contextlib
import json
import os
import time
from pathlib import Path
from unittest import mock

import cli
import map_agent
import vis_nav_sdk
import vis_nav_sdk.rest as rest
from hosted_support import CHALLENGE_ID, SERVER, EventWriter, ObservedAgent, guard_client
from isolated_viewer import IsolatedViewer
from prepare_run import REFERENCE, create_run
from vis_nav_sdk.agent import preflight
from vis_nav_sdk.session import check_decoder
from vis_nav_sdk.ui import UI


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("recovery",))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--viewer", action="store_true")
    mode.add_argument("--headless", action="store_true")
    parser.add_argument("--offline-check", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline_check and not UI().interactive:
        raise SystemExit(
            "Refusing launch: an interactive terminal is required for SDK confirmation."
        )
    if not args.offline_check:
        raise SystemExit("Hosted recovery launch is disabled pending QUIT policy clarification.")
    root = Path.cwd()
    directory, data = create_run(
        root, args.variant, label="offline" if args.offline_check else "manual"
    )
    manifest_path = directory / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["viewer_mode"] = "isolated_sdk_viewer" if args.viewer else "headless"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Private run directory: {directory}", flush=True)
    print(f"Challenge ID: {CHALLENGE_ID}; server: {SERVER}", flush=True)
    print(
        "The SDK must explicitly identify an unrestricted development challenge "
        "before reservation.",
        flush=True,
    )
    if not args.offline_check:
        cli.load_dotenv(REFERENCE / ".env")
    started = time.monotonic()
    with mock.patch.dict(os.environ, {"VIS_NAV_OFFLINE_EXPERIMENT": "1"}):
        agent = map_agent.MapAgent(data)
    writer = EventWriter(directory)
    observed = ObservedAgent(agent, writer)
    viewer = None
    try:
        check_decoder()
        if args.viewer:
            viewer = IsolatedViewer()
            try:
                viewer.open()
            except Exception as exc:
                raise SystemExit(
                    f"Viewer failed before any session: {type(exc).__name__}; use --headless."
                ) from exc
        if args.offline_check:
            preflight(observed)
            (directory / "offline_preflight.json").write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "variant": args.variant,
                        "viewer": args.viewer,
                        "map_shape": list(agent.store.grid.log_odds.shape),
                        "nodes": agent.planner.n,
                        "edges": len(agent.planner.pairs),
                        "elapsed_s": time.monotonic() - started,
                        "hosted_calls": 0,
                    },
                    indent=2,
                )
                + "\n"
            )
            print("Offline SDK preflight passed; no server was contacted.", flush=True)
            return
        # This patch wraps only the SDK's own read-only identity/quota checks when YOU run it.
        with mock.patch.object(rest, "Client", guard_client(rest.Client)):
            result = vis_nav_sdk.run(
                observed,
                CHALLENGE_ID,
                server=SERVER,
                viewer=viewer if args.viewer else False,
                fps=0,
                check=True,
                confirm=True,
                browser=False,
            )
        print(f"Run returned: {result}", flush=True)
    except BaseException as exc:
        with contextlib.suppress(Exception):
            (directory / "launcher_error.json").write_text(
                json.dumps({"type": type(exc).__name__}) + "\n"
            )
        raise
    finally:
        if viewer is not None:
            viewer.close()
        # SDK normally calls finish; this also records failures before a session is opened.
        if writer.thread is None:
            writer.finish()


if __name__ == "__main__":
    main()
