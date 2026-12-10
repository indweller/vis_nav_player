"""Run the real SDK preflight on a private offline Recovery C dataset."""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
from pathlib import Path
from unittest import mock

import map_agent
from hosted_support import EventWriter
from managed_agent import ManagedAgent
from recording import RecordingAgent
from vis_nav_sdk.agent import preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    output = args.run / "integrated_sdk_preflight.json"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    with mock.patch.dict(os.environ, {"VIS_NAV_OFFLINE_EXPERIMENT": "1"}):
        agent = map_agent.MapAgent(args.run / "data")

    class NoDisplay:
        def poll(self):
            raise AssertionError("SDK preflight must not read the viewer")

    with tempfile.TemporaryDirectory() as temp:
        managed = ManagedAgent(agent, NoDisplay())
        recorded = RecordingAgent(managed, EventWriter(temp))
        with mock.patch.object(
            socket.socket, "connect", side_effect=AssertionError("network forbidden")
        ):
            preflight(recorded)
    result = {"status": "passed", "sdk_preflight": "real SDK and Recovery C", "hosted_calls": 0}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
