"""Restartable local display; GUI work never runs on the navigation thread."""

from __future__ import annotations

import contextlib
import queue
import threading

from hosted_pygame_bridge import Controls, HostedPygameBridge


class RestartableDisplay:
    def __init__(self):
        self._lock = threading.Lock()
        self._bridge = None
        self._restarting = False
        self._closed = False
        self._frames = queue.Queue(maxsize=1)
        threading.Thread(target=self._send_frames, daemon=True).start()

    def restart(self):
        """Return immediately; an operator must explicitly rearm control separately."""
        with self._lock:
            if self._closed or self._restarting:
                return False
            self._restarting = True
            old, self._bridge = self._bridge, None

        def replace():
            new = None
            try:
                if old:
                    old.close()
                new = HostedPygameBridge()
                new.start()
                with self._lock:
                    if not self._closed:
                        self._bridge, new = new, None
            finally:
                if new:
                    new.close()
                with self._lock:
                    self._restarting = False

        threading.Thread(target=replace, daemon=True).start()
        return True

    def poll(self):
        with self._lock:
            bridge = self._bridge
        return bridge.poll() if bridge else Controls(alive=False, fresh=False)

    def offer(self, image):
        try:
            self._frames.put_nowait(image)
        except queue.Full:
            try:
                self._frames.get_nowait()
                self._frames.put_nowait(image)
            except (queue.Empty, queue.Full):
                pass

    def _send_frames(self):
        while True:
            item = self._frames.get()
            if item is None:
                return
            with self._lock:
                bridge = self._bridge
            if bridge:
                with contextlib.suppress(Exception):
                    bridge.show(item)

    def close(self):
        with self._lock:
            self._closed = True
            old, self._bridge = self._bridge, None
        if old:
            threading.Thread(target=old.close, daemon=True).start()
        with contextlib.suppress(queue.Full):
            self._frames.put_nowait(None)
