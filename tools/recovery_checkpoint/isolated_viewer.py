"""Nonblocking adapter to the SDK viewer, isolated from navigation and credentials."""

import contextlib
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from vis_nav_sdk.viewer import Viewer


class IsolatedViewer(Viewer):
    def __init__(self, *, env_extra=None):
        super().__init__()
        self.messages = queue.Queue(maxsize=3)
        self.process = None
        self.ready = threading.Event()
        self.rendered = threading.Event()
        self.state = "new"
        self.last_frame_at = 0.0
        self.dropped = 0
        self.env_extra = env_extra or {}

    def open(self):
        if self.process is not None:
            return
        allowed = (
            "HOME",
            "PATH",
            "TMPDIR",
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XDG_RUNTIME_DIR",
            "SDL_VIDEODRIVER",
            "SDL_AUDIODRIVER",
            "PYGAME_HIDE_SUPPORT_PROMPT",
        )
        env = {name: os.environ[name] for name in allowed if name in os.environ}
        env.update(self.env_extra)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        worker = Path(__file__).with_name("display_worker.py")
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(worker)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            close_fds=True,
        )
        threading.Thread(target=self._read_status, daemon=True).start()
        if not self.ready.wait(8) or self.state != "ready":
            self.process.terminate()
            raise RuntimeError("Official viewer could not initialize; use --headless")
        threading.Thread(target=self._send, daemon=True).start()

    def _read_status(self):
        try:
            for raw in iter(self.process.stdout.readline, b""):
                message = raw.decode("utf-8", "replace").strip()
                if message == "READY":
                    self.state = "ready"
                    self.ready.set()
                elif message == "RENDERED":
                    self.rendered.set()
                elif message == "CLOSED" or message.startswith("ERROR"):
                    self.state = "closed" if message == "CLOSED" else "error"
                    self.ready.set()
        except Exception:
            self.state = "error"
            self.ready.set()
        finally:
            if self.state == "ready":
                self.state = "closed"

    def _send(self):
        try:
            while True:
                item = self.messages.get()
                data = pickle.dumps(item, protocol=5)
                self.process.stdin.write(struct.pack("!I", len(data)) + data)
                self.process.stdin.flush()
                if item["kind"] == "stop":
                    return
        except Exception:
            self.state = "error"

    def _offer(self, item):
        try:
            if self.process is None or self.process.poll() is not None or self.state != "ready":
                self.dropped += 1
                return
            self.messages.put_nowait(item)
        except Exception:
            self.dropped += 1

    def attach(self, info, *, report_link=None):
        try:
            self._offer(
                {
                    "kind": "attach",
                    "camera": {"width": info.camera.width, "height": info.camera.height},
                    "challenge_name": str(info.challenge.get("name", "development")),
                    "limits": {
                        "attempts_allowed": info.limits.attempts_allowed,
                        "attempts_used": info.limits.attempts_used,
                        "max_steps": info.limits.max_steps,
                    },
                    "session_id": str(info.session_id),
                    "targets": [x.copy() for x in info.targets],
                }
            )
        except Exception:
            self.dropped += 1

    def update(self, obs, telemetry, agent):
        try:
            now = time.monotonic()
            if now - self.last_frame_at < 1 / 15:
                return
            self.last_frame_at = now
            last = telemetry.last
            fields = (
                "rtt_ms",
                "server_ms",
                "network_ms",
                "decode_ms",
                "think_ms",
                "repeat",
                "payload_bytes",
            )
            snapshot = {
                "last": None if last is None else {n: getattr(last, n) for n in fields},
                "values": {
                    n: telemetry.values(n)
                    for n in ("rtt_ms", "server_ms", "network_ms", "decode_ms", "think_ms")
                },
                "rate": telemetry.steps_per_second(),
            }
            self._offer(
                {
                    "kind": "frame",
                    "image": obs.image.copy(),
                    "step": obs.step,
                    "steps_left": obs.steps_left,
                    "hud": list(agent.hud()),
                    "telemetry": snapshot,
                }
            )
        except Exception:
            self.dropped += 1

    def hold(self, message, timeout=None):
        return None

    def close(self):
        self._offer({"kind": "stop"})
        process = self.process
        if process is not None:

            def cleanup():
                try:
                    process.wait(timeout=2)
                except Exception:
                    with contextlib.suppress(Exception):
                        process.terminate()

            threading.Thread(target=cleanup, daemon=True).start()
