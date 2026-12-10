"""
Loop closures and merges of an ORB-SLAM3 build, real or false, judged by the map agent's poses.

    uv run source/eval/eval_orb_events.py --data data/<id> --suffix _s1 --log <log> --out <png>

``--log`` is the build's $ORB_SIM3_LOG. Each ``loop`` / ``merge`` line names the current keyframe
and the one it matched; their frames (the ``kf`` lines give the timestamp) have a map agent pose
(``poses_<route>`` of map_graph.npz): the event is real if those two poses are within
REAL_M and REAL_DEG, false otherwise. The map agent is only the reference.

Per event: the two frames, their distance and yaw difference in the reference, the correction
the event applied (translation, yaw; the largest keyframe shift of the correction), the Sim3
inliers (projection matches of the candidate: ``bow`` lines of a log from a build with the
instrumented LoopClosing) and the covisible keyframes that agreed with it (``covis``, of the 3
asked; ``n``: the coincidences when it fired).

The plot: the keyframes of the spawn map over the reference trajectory, coloured by their
residual to the whole-map floor-plane Sim(3) fit (``eval_orb_frame_fit.fit``), false events as
red lines from the current to the matched keyframe, and the residual along the time of the build
with the events. Regions of residual above ``--large``
are listed with how they begin (step or slope, the events whose correction touched them).
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from eval_orb_frame_fit import fit
from geometry import wrap
from orbslam_nav.build_map import frame_of, map_path

REAL_M, REAL_DEG = 0.3, 20.0
NUMBER = r"(-?[\d.]+(?:e-?\d+)?)"


class Event(NamedTuple):
    kind: str
    cur: int
    matched: int
    map_id: int
    t_cur: float
    t_matched: float
    distance: float
    yaw: float
    shift: float
    turn: float
    moved: float
    t_from: float
    t_to: float
    inliers: int | None
    covis: int | None
    chain: int | None

    @property
    def real(self) -> bool:
        return self.distance < REAL_M and self.yaw < REAL_DEG


def parse(log: Path) -> list[dict]:
    """The events of the log in order, with what is logged around them."""
    stamp: dict[int, tuple[int, float]] = {}
    events: list[dict] = []
    bows: dict[tuple[str, int], dict] = {}
    coinc: dict[tuple[str, int], list[dict]] = {}
    open_event = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("kf "):
            m = re.match(r"kf id=(\d+) map=(\d+) time=([\d.]+)", line)
            stamp[int(m[1])] = (int(m[2]), float(m[3]))
        elif m := re.match(r"bow (loop|merge) kf=(\d+) matched=(\d+) proj=(\d+) covis=(\d+)", line):
            bows[m[1], int(m[3])] = {"proj": int(m[4]), "covis": int(m[5])}
            coinc[m[1], int(m[3])] = []
        elif m := re.match(r"coinc (loop|merge) kf=(\d+) matched=(\d+) n=(\d+) proj=(\d+)", line):
            coinc.setdefault((m[1], int(m[3])), []).append({"n": int(m[4]), "proj": int(m[5])})
        elif m := re.match(
            rf"(loop|merge) kf=(\d+),(\d+) scale={NUMBER} t={NUMBER},{NUMBER},{NUMBER} "
            rf"angle={NUMBER} yaw={NUMBER}",
            line,
        ):
            t = np.array([float(m[5]), float(m[6]), float(m[7])])
            open_event = {
                "kind": m[1],
                "cur": int(m[2]),
                "matched": int(m[3]),
                "shift": float(np.linalg.norm(t)),
                "turn": abs(float(m[9])),
                "bow": bows.get((m[1], int(m[3]))),
                "coinc": coinc.get((m[1], int(m[3])), []),
                "moved": float("nan"),
                "t_from": float("nan"),
                "t_to": float("nan"),
            }
            events.append(open_event)
        elif open_event and (
            m := re.match(
                rf"cons (loop|merge)_end kf={open_event['cur']} .*?touched kfs=\d+ "
                rf"\(median {NUMBER} max {NUMBER} m, t={NUMBER}\.\.{NUMBER}",
                line,
            )
        ):
            open_event.update(moved=float(m[3]), t_from=float(m[4]), t_to=float(m[5]))
            open_event = None
    for e in events:
        e["map_id"], e["t_cur"] = stamp[e["cur"]]
        e["t_matched"] = stamp[e["matched"]][1]
    return events


def classify(raw: list[dict], graph: dict[int, np.ndarray], lengths: np.ndarray) -> list[Event]:
    def pose(t: float) -> np.ndarray:
        r, f = frame_of(np.array([t]), lengths)
        return graph[int(r[0])][int(f[0])]

    out = []
    for e in raw:
        a, b = pose(e["t_cur"]), pose(e["t_matched"])
        bow, coinc = e["bow"], e["coinc"]
        out.append(
            Event(
                e["kind"], e["cur"], e["matched"], e["map_id"], e["t_cur"], e["t_matched"],
                float(np.hypot(*(a[:2] - b[:2]))), math.degrees(abs(float(wrap(a[2] - b[2])))),
                e["shift"], e["turn"], e["moved"], e["t_from"], e["t_to"],
                bow["proj"] if bow else None, bow["covis"] if bow else None,
                (coinc[-1]["n"] if coinc else bow["covis"]) if bow else None,
            )
        )  # fmt: skip
    return out


def regions(t: np.ndarray, residual: np.ndarray, large: float, gap: float) -> list[tuple[int, int]]:
    """Index ranges (first, last) of the keyframes (in time order) above ``large``, runs closer
    than ``gap`` seconds joined."""
    above = np.where(residual > large)[0]
    if not len(above):
        return []
    out, start = [], above[0]
    for prev, cur in zip(above[:-1], above[1:], strict=True):
        if t[cur] - t[prev] > gap:
            out.append((start, prev))
            start = cur
    return [*out, (start, above[-1])]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--suffix", required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--large", type=float, default=1.0, help="residual (m) of a large region")
    p.add_argument("--gap", type=float, default=10.0, help="seconds that join two large runs")
    args = p.parse_args()
    os.environ["ORB_CACHE_SUFFIX"] = args.suffix
    with np.load(map_path(args.data)) as saved:
        kf_map, kf_time, lengths = saved["kf_map"], saved["kf_time"], saved["lengths"]
        states = saved["track_state"] if "track_state" in saved.files else None
    with np.load(args.data / "map_graph.npz") as g:
        graph = {k: g[f"poses_{k}"] for k in range(len(lengths))}
    events = classify(parse(args.log), graph, lengths)
    spawn_map = kf_map[int(np.argmin(kf_time))]
    keep = np.where(kf_map == spawn_map)[0]
    order = keep[np.argsort(kf_time[keep])]
    f = fit(args.data)
    # fit.residual follows ``keep`` (index order); in time order:
    by_index = dict(zip(keep.tolist(), f.residual, strict=True))
    t = kf_time[order]
    residual = np.array([by_index[i] for i in order.tolist()])
    route, frame = frame_of(t, lengths)
    xy = np.array([graph[r][fr][:2] for r, fr in zip(route, frame, strict=True)])

    print(f"{args.data.name} {args.suffix}: {len(events)} events, spawn map {spawn_map}")
    print(
        f"{'#':>3} {'kind':<5}{'map':>4}{'cur':>6}{'match':>6} {'route:frame cur':>16}"
        f"{'route:frame match':>19}{'dist m':>8}{'yaw':>7}  {'real':<5}"
        f"{'shift m':>8}{'turn':>7}{'moved m':>8}{'inl':>5}{'cov':>4}{'n':>3}"
    )
    for i, e in enumerate(events, 1):
        rc, fc = frame_of(np.array([e.t_cur]), lengths)
        rm, fm = frame_of(np.array([e.t_matched]), lengths)
        print(
            f"{i:>3} {e.kind:<5}{e.map_id:>4}{e.cur:>6}{e.matched:>6} {f'{rc[0]}:{fc[0]}':>16}"
            f"{f'{rm[0]}:{fm[0]}':>19}{e.distance:>8.2f}{e.yaw:>7.1f}  "
            f"{'real' if e.real else 'FALSE':<5}{e.shift:>8.3f}{e.turn:>7.2f}{e.moved:>8.3f}"
            f"{e.inliers if e.inliers is not None else '-':>5}"
            f"{e.covis if e.covis is not None else '-':>4}"
            f"{e.chain if e.chain is not None else '-':>3}"
        )

    def med(values: list) -> str:
        values = [v for v in values if v is not None and not math.isnan(v)]
        if not values:
            return "n/a"
        return f"{np.median(values):.2f} ({min(values):.2f}..{max(values):.2f})"

    for real in (True, False):
        for kind in ("loop", "merge"):
            g = [e for e in events if e.real == real and e.kind == kind]
            if g:
                print(
                    f"{'real' if real else 'false':<5} {kind:<5}{len(g):>3}: "
                    f"inliers {med([e.inliers for e in g])}; covis {med([e.covis for e in g])}; "
                    f"shift m {med([e.shift for e in g])}; turn deg {med([e.turn for e in g])}; "
                    f"moved m {med([e.moved for e in g])}"
                )
    wrong = [e for e in events if e.distance >= 1.0 or e.yaw >= 45.0]
    print(f"events at >= 1 m or >= 45 deg in the reference: {len(wrong)}")
    print(
        f"residual of {len(t)} keyframes: median {np.median(residual):.2f} "
        f"p90 {np.percentile(residual, 90):.2f} max {residual.max():.2f} m"
    )

    def around(time: float) -> str:
        after = residual[(t > time) & (t <= time + 3.0)]
        before = residual[(t < time) & (t >= time - 3.0)]
        if not len(after) or not len(before):
            return "not in the spawn map"
        return f"{np.median(before):.2f} -> {np.median(after):.2f} m"

    dt = float(np.load(map_path(args.data))["dt"])
    for lo, hi in regions(t, residual, args.large, args.gap):
        below = np.where(residual[:lo] < args.large / 2)[0]
        start = below[-1] if len(below) else 0
        window = np.arange(max(lo - 5, 0), min(lo + 6, len(t)))
        step = np.abs(np.diff(residual[window])).max() if len(window) > 1 else float("nan")

        # the events whose current or matched keyframe is within 10 s of the region's start / end
        def near(time: float) -> str:
            hits = [
                f"#{i}{'' if e.real else 'F'}"
                for i, e in enumerate(events, 1)
                if min(abs(e.t_cur - time), abs(e.t_matched - time)) < 10.0
            ]
            return ", ".join(hits) or "none"

        st = ""
        if states is not None:
            idx = int(np.rint(t[lo] / dt))
            near_states = states[max(idx - 150, 0) : idx + 150]
            kinds, counts = np.unique(near_states, return_counts=True)
            seen = dict(zip(kinds.tolist(), counts.tolist(), strict=True))
            st = f"; tracking states within 5 s: {seen}"
        print(
            f"large region t={t[lo]:.1f}..{t[hi]:.1f} s "
            f"(route {route[lo]} frames {frame[lo]}..{frame[hi]}), "
            f"peak {residual[lo : hi + 1].max():.2f} m; from <{args.large / 2:.1f} m over "
            f"{t[lo] - t[start]:.1f} s ({int(lo - start)} keyframes); largest keyframe step "
            f"within +-5 keyframes of its start {step:.2f} m; events within 10 s of its start: "
            f"{near(t[lo])}; of its end: {near(t[hi])}{st}"
        )
    print("residual around the false events (median 3 s before -> 3 s after):")
    for i, e in enumerate(events, 1):
        if not e.real:
            print(
                f"  #{i} {e.kind} t={e.t_cur:.1f} s: current keyframe {around(e.t_cur)}; "
                f"matched (t={e.t_matched:.1f} s) {around(e.t_matched)}"
            )

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 14), height_ratios=[3, 1.4])
    ax.plot(*np.vstack([graph[r][:, :2] for r in graph]).T, ".", c="0.85", ms=1)
    sc = ax.scatter(*xy.T, c=residual, s=8, cmap="viridis", vmax=args.large * 3)
    for e in events:
        rc, fc = frame_of(np.array([e.t_cur, e.t_matched]), lengths)
        a, b = (graph[int(r)][int(fr)][:2] for r, fr in zip(rc, fc, strict=True))
        if e.real:
            ax.plot(*a, "o", c="tab:green", ms=4, mfc="none")
        else:
            ax.plot(*zip(a, b, strict=True), "-", c="red", lw=1)
            ax.plot(*a, "x", c="red", ms=7)
            ax.plot(*b, "o", c="red", ms=4, mfc="none")
    ax.set_aspect("equal")
    ax.set_title(
        f"{args.data.name} {args.suffix}: {sum(e.real for e in events)} real events (green o), "
        f"{sum(not e.real for e in events)} false (red: x current, o matched)"
    )
    fig.colorbar(sc, ax=ax, label="residual to the map agent (m)", shrink=0.6)
    bx.plot(t, residual, "-", c="0.3", lw=0.8)
    for i, e in enumerate(events, 1):
        colour = "tab:green" if e.real else "red"
        bx.axvline(e.t_cur, c=colour, lw=0.8, alpha=0.7)
        if not e.real:
            bx.text(e.t_cur, bx.get_ylim()[1], f"#{i}", color="red", fontsize=6, va="top")
    for lo, hi in regions(t, residual, args.large, args.gap):
        bx.axvspan(t[lo], t[hi], ymax=0.06, color="k")
    ends = np.cumsum(lengths) * float(np.load(map_path(args.data))["dt"])
    for x in ends[:-1]:
        bx.axvline(x, c="k", ls=":", lw=0.8)
    bx.set_xlabel("time of the build (s); dotted: route ends; black bar: large regions")
    bx.set_ylabel("residual (m)")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
