"""Isolated GUI worker: stdlib + pygame ONLY; launched as a fresh interpreter.

Never import the hosted launcher, vis_nav_sdk, OpenCV, or numpy in this module.
Parent sends newline-delimited JSON with base64 JPEG frames on stdin; the worker
publishes heartbeat/keyboard snapshots as JSON on stdout. No network access.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import queue
import sys
import threading
import time

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

WIDTH, HEIGHT = 1180, 678
HOTKEYS = {"m", "a", "space", "escape", "y", "n"}


def _frame_reader(incoming: queue.Queue[bytes | None]):
    for line in sys.stdin:
        try:
            message = json.loads(line)
            if message.get("type") == "frame":
                frame = base64.b64decode(message["jpeg"], validate=True)
                try:
                    incoming.put_nowait(frame)
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        incoming.get_nowait()
                    with contextlib.suppress(queue.Full):
                        incoming.put_nowait(frame)
            elif message.get("type") == "stop":
                break
        except (ValueError, KeyError, TypeError):
            continue
    with contextlib.suppress(queue.Full):
        incoming.put_nowait(None)


def _emit(keys, pulses):
    data = {"type": "state", "keys": sorted(keys), "pulses": sorted(pulses), "at": time.monotonic()}
    print(json.dumps(data, separators=(",", ":")), flush=True)


def main() -> int:
    import pygame

    pygame.init()
    window = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Navigation display | M manual, A auto, arrows drive")
    clock = pygame.time.Clock()
    keys = set()
    pulses = set()
    incoming: queue.Queue[bytes | None] = queue.Queue(maxsize=2)
    threading.Thread(target=_frame_reader, args=(incoming,), daemon=True).start()
    keymap = {
        pygame.K_UP: "up",
        pygame.K_DOWN: "down",
        pygame.K_LEFT: "left",
        pygame.K_RIGHT: "right",
        pygame.K_m: "m",
        pygame.K_a: "a",
        pygame.K_SPACE: "space",
        pygame.K_ESCAPE: "escape",
        pygame.K_y: "y",
        pygame.K_n: "n",
    }
    last_emit = 0.0
    try:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    # Window close/crash is NOT an SDK QUIT request. SDK will safe-hold.
                    running = False
                    break
                if event.type == pygame.WINDOWFOCUSLOST:
                    keys.clear()
                if event.type not in (pygame.KEYDOWN, pygame.KEYUP):
                    continue
                key = keymap.get(event.key)
                if key is None:
                    continue
                if event.type == pygame.KEYDOWN:
                    if key not in keys:
                        keys.add(key)
                        if key in HOTKEYS:
                            pulses.add(key)
                else:
                    keys.discard(key)
            while True:
                try:
                    item = incoming.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    running = False
                    break
                try:
                    # Native pygame decoder avoids importing OpenCV/SDL from cv2.
                    surface = pygame.image.load(io.BytesIO(item), "frame.jpg")
                    window.blit(surface, (0, 0))
                    pygame.display.flip()
                except (pygame.error, ValueError) as exc:
                    print(f"[PYGAME WORKER] frame decode failed: {exc}", file=sys.stderr)
            now = time.monotonic()
            if now - last_emit >= 0.05 or pulses:
                _emit(keys, pulses)
                pulses.clear()
                last_emit = now
            clock.tick(30)
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
