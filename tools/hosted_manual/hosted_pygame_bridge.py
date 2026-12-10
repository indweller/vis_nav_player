"""Separate-process Pygame interface for the *hosted SDK robot* (never a simulator).

The SDK owns the agent and sends/receives one robot action per observation.
Pygame receives JPEG snapshots and publishes keyboard state/events through IPC.
No private keys, SDK objects, world/truth objects, or robot actions cross this bridge.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

W, H, HUD_H = 590, 490, 188
MANUAL_STALE_S = 0.8
KEYS = {"up", "down", "left", "right", "m", "a", "space", "escape", "y", "n"}


def canvas_xy(x, y, origin, res, shape, width, height):
    """World xy -> vertically flipped, aspect-ratio-preserving map canvas pixels."""
    rows, cols = shape
    scale = min(width / cols, height / rows)
    ox, oy = (width - cols * scale) / 2, (height - rows * scale) / 2
    return (
        int(round(ox + ((float(x) - origin[0]) / res + 0.5) * scale)),
        int(round(oy + (rows - 0.5 - (float(y) - origin[1]) / res) * scale)),
    )


class EstimatedMapRenderer:
    def __init__(self, grid, *, width=W, height=H, exploration=()):
        walls = np.asarray(grid.occupied(), dtype=bool)
        if walls.ndim != 2 or not walls.size:
            raise ValueError("expected 2D estimated occupancy grid")
        self.origin = np.asarray(grid.origin, dtype=float).copy()
        self.res = float(grid.res)
        self.shape = walls.shape
        self.width, self.height = width, height
        self.base = np.full((height, width, 3), 239, dtype=np.uint8)
        rows, cols = self.shape
        scale = min(width / cols, height / rows)
        rw, rh = max(1, round(cols * scale)), max(1, round(rows * scale))
        tiles = np.full((rows, cols, 3), (225, 230, 232), dtype=np.uint8)
        tiles[walls] = (48, 48, 48)
        view = cv2.resize(cv2.flip(tiles, 0), (rw, rh), interpolation=cv2.INTER_NEAREST)
        x0, y0 = (width - rw) // 2, (height - rh) // 2
        self.base[y0 : y0 + rh, x0 : x0 + rw] = view
        # These are mapped exploration poses, not the robot's live trajectory.
        for points, color in zip(
            exploration, ((190, 140, 100), (100, 155, 220), (110, 175, 110)), strict=False
        ):
            if len(points) > 1:
                pp = np.array([self.at(*p[:2]) for p in points], dtype=np.int32)
                cv2.polylines(self.base, [pp.reshape(-1, 1, 2)], False, color, 1, cv2.LINE_AA)

    def at(self, x, y):
        return canvas_xy(x, y, self.origin, self.res, self.shape, self.width, self.height)

    def render(self, *, estimate=None, goal=None, path=None, waypoint=None, history=()):
        image = self.base.copy()

        def poly(points, color, thickness=2):
            if points is not None and len(points) > 1:
                pp = np.array([self.at(*p[:2]) for p in points], dtype=np.int32)
                cv2.polylines(image, [pp.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)

        poly(path, (220, 30, 220), 2)  # magenta: current plan
        poly(history, (25, 130, 255), 2)  # orange: estimated traveled trajectory
        if goal is not None:
            p = self.at(*goal[:2])
            cv2.circle(image, p, 7, (30, 150, 45), -1)
            q = self.at(goal[0] + 0.17 * math.cos(goal[2]), goal[1] + 0.17 * math.sin(goal[2]))
            cv2.arrowedLine(image, p, q, (30, 150, 45), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.putText(
                image,
                "GOAL",
                (p[0] + 9, p[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (20, 115, 30),
                1,
                cv2.LINE_AA,
            )
        if waypoint is not None:
            cv2.circle(image, self.at(*waypoint[:2]), 7, (20, 165, 240), 2, cv2.LINE_AA)
        if estimate is not None:
            x, y, yaw = map(float, estimate[:3])
            p = self.at(x, y)
            q = self.at(x + 0.17 * math.cos(yaw), y + 0.17 * math.sin(yaw))
            cv2.circle(image, p, 7, (30, 35, 218), -1, cv2.LINE_AA)
            cv2.arrowedLine(image, p, q, (30, 35, 218), 3, cv2.LINE_AA, tipLength=0.35)
        return image


def render_snapshot(camera, map_image, *, lines=(), width=W, height=H):
    """Render estimated-only side-by-side view (BGR). No simulator truth input."""
    full = np.full((height + HUD_H, 2 * width, 3), (36, 38, 41), dtype=np.uint8)

    def paste(frame, offset):
        if frame is None:
            return
        src = np.asarray(frame, dtype=np.uint8)
        if src.ndim == 2:
            src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        h, w = src.shape[:2]
        if not h or not w:
            return
        s = min(width / w, height / h)
        rw, rh = max(1, round(w * s)), max(1, round(h * s))
        scaled = cv2.resize(src, (rw, rh), interpolation=cv2.INTER_AREA)
        x0, y0 = offset + (width - rw) // 2, (height - rh) // 2
        full[y0 : y0 + rh, x0 : x0 + rw] = scaled[:height, :width]

    paste(camera, 0)
    paste(map_image, width)
    cv2.putText(
        full,
        "HOSTED CAMERA",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        full,
        "RECONSTRUCTED MAP (ESTIMATES ONLY)",
        (width + 10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    for i, line in enumerate(list(lines)[:7]):
        cv2.putText(
            full,
            str(line)[:170],
            (15, height + 25 + 25 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (232, 234, 237),
            1,
            cv2.LINE_AA,
        )
    return full


@dataclass
class Controls:
    keys: frozenset[str] = frozenset()
    pulses: frozenset[str] = frozenset()
    alive: bool = True
    fresh: bool = False


class HostedPygameBridge:
    """Start a clean Python interpreter that imports ONLY the Pygame worker.

    macOS spawn-imported the parent launcher/SDK (and OpenCV's SDL linkage).
    The standalone worker imports neither the SDK nor cv2, so GUI creation
    occurs in precisely one explicit place in our own code.

    stdout carries status JSON; stdin carries the latest JPEG in base64 JSON.
    Both pipes are serviced by daemon threads so a slow GUI cannot block an
    SDK action request. The queue is bounded to avoid unbounded frame buildup.
    """

    def __init__(self):
        self.process = None
        self.started = False
        self.frames = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._held = frozenset()
        self._pulses = set()
        self._heartbeat = 0.0
        self._threads = []

    @property
    def last_heartbeat(self):
        with self._lock:
            return self._heartbeat

    @staticmethod
    def _worker_path():
        return Path(__file__).with_name("hosted_pygame_worker.py")

    def start(self):
        if self.started:
            raise RuntimeError("Pygame worker already started")
        worker = self._worker_path()
        if not worker.is_file():
            raise FileNotFoundError(f"Pygame worker missing: {worker}")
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
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(worker)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # keep any worker startup traceback in the user's terminal
            bufsize=1,
            text=True,
            env=env,
        )
        self.started = True
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._status_reader, daemon=True, name="pygame-status"),
            threading.Thread(target=self._frame_writer, daemon=True, name="pygame-frames"),
        ]
        for thread in self._threads:
            thread.start()

    def _status_reader(self):
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            try:
                message = json.loads(line)
                if message.get("type") != "state":
                    continue
                held = frozenset(message.get("keys", ())) & KEYS
                pulses = set(message.get("pulses", ())) & KEYS
            except (ValueError, TypeError, AttributeError):
                continue
            with self._lock:
                self._held = held
                self._pulses.update(pulses)
                self._heartbeat = time.monotonic()
        with self._lock:
            self._held = frozenset()

    def _frame_writer(self):
        assert self.process is not None and self.process.stdin is not None
        try:
            while not self._stop.is_set():
                try:
                    jpeg = self.frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                if jpeg is None:
                    break
                payload = {"type": "frame", "jpeg": base64.b64encode(jpeg).decode("ascii")}
                self.process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
                self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # Worker exited: polling will see dead/stale and request safe-hold.
        finally:
            with contextlib.suppress(OSError):
                self.process.stdin.close()

    def poll(self) -> Controls:
        alive = bool(self.started and self.process is not None and self.process.poll() is None)
        now = time.monotonic()
        with self._lock:
            fresh = alive and bool(now - self._heartbeat < MANUAL_STALE_S)
            held = self._held if fresh else frozenset()
            pulses = frozenset(self._pulses) if fresh else frozenset()
            self._pulses.clear()
            if not fresh:
                self._held = frozenset()
        return Controls(held, pulses, alive=alive, fresh=fresh)

    def show(self, frame):
        if not self.started or self.process is None or self.process.poll() is not None:
            return
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return
        item = encoded.tobytes()
        try:
            self.frames.put_nowait(item)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self.frames.get_nowait()
            with contextlib.suppress(queue.Full):
                self.frames.put_nowait(item)

    def close(self):
        if not self.started:
            return
        self._stop.set()
        with contextlib.suppress(queue.Full):
            self.frames.put_nowait(None)
        process = self.process
        if process is not None:
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
            if process.stdout is not None:
                process.stdout.close()
        self.started = False
        with self._lock:
            self._held = frozenset()
            self._pulses.clear()
            self._heartbeat = 0.0
