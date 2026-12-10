"""Read-only subprocess running the installed SDK's official Viewer."""

import contextlib
import pickle
import queue
import statistics
import struct
import sys
import threading
from types import SimpleNamespace

from vis_nav_sdk.viewer import Viewer

incoming = queue.Queue(maxsize=3)


def read_exact(count):
    result = bytearray()
    while len(result) < count:
        data = sys.stdin.buffer.read(count - len(result))
        if not data:
            return None
        result.extend(data)
    return result


def reader():
    while True:
        header = read_exact(4)
        if header is None:
            return
        size = struct.unpack("!I", header)[0]
        payload = read_exact(size)
        if payload is None:
            return
        message = pickle.loads(payload)
        if message["kind"] in ("attach", "stop", "close_display"):
            incoming.put(message)
        else:
            with contextlib.suppress(queue.Full):
                incoming.put_nowait(message)


class Telemetry:
    def __init__(self, values):
        self.last = SimpleNamespace(**values["last"]) if values["last"] else None
        self._values = values["values"]
        self._rate = values["rate"]

    def steps_per_second(self):
        return self._rate

    def values(self, name):
        return self._values.get(name, [])

    def median(self, name):
        values = self.values(name)
        return statistics.median(values) if values else None


def main():
    viewer = Viewer(title="vis-nav — read-only hosted view")
    try:
        viewer.open()
        print("READY", flush=True)
        threading.Thread(target=reader, daemon=True).start()
        attached = False
        while not viewer.closed:
            try:
                item = incoming.get(timeout=0.03)
            except queue.Empty:
                viewer.pump()
                continue
            if item["kind"] in ("stop", "close_display"):
                break
            if item["kind"] == "attach":
                info = SimpleNamespace(
                    camera=SimpleNamespace(**item["camera"]),
                    challenge={"name": item["challenge_name"]},
                    limits=SimpleNamespace(**item["limits"]),
                    session_id=item["session_id"],
                    targets=item["targets"],
                )
                viewer.attach(info)
                attached = True
            elif item["kind"] == "frame" and attached:
                obs = SimpleNamespace(
                    image=item["image"], step=item["step"], steps_left=item["steps_left"]
                )
                agent = SimpleNamespace(hud=lambda hud=item["hud"]: hud, panel=lambda: None)
                viewer.update(obs, Telemetry(item["telemetry"]), agent)
                print("RENDERED", flush=True)
        print("CLOSED", flush=True)
    except BaseException as exc:
        print(f"ERROR {type(exc).__name__}", flush=True)
    finally:
        with contextlib.suppress(Exception):
            viewer.close()


if __name__ == "__main__":
    main()
