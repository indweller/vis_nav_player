"""
Where does the ORB-SLAM3 estimate of a run part from the map agent's own?

    uv run source/eval/eval_orb_runlog.py --log results/runs/<challenge>/<run> --data data/<id>

``--log`` is a run log of orbslam_nav/orb_map_agent.py (events.jsonl, images/, setup.json). Its
frames are replayed through ``map_agent.MapAgent``'s localiser on the map agent's own map (the
reference: SIFT frames, nothing of ORB-SLAM3), each tick fed the previous tick's action as
eval/replay_log.py does, from the spawn (0, 0, 0). The reference is aligned to the ORB estimate
by the rigid transform (rotation and translation) that takes its pose at the spawn (tick 0) to the
ORB estimate's there. ``--data`` defaults to the folder of the atlas in setup.json.

Writes <out>/runlog.png (default results/orbslam/eval/runlog/<run>/): the two estimates over time
(x, y, and the distance between them) and top-down, with the relocalisations the atlas accepted
(green) and not (grey), the fixes the localiser gating rejected (red), the goal and the first tick
the two are more than --threshold apart. Prints when and where that is, and what ORB-SLAM3 was
doing there.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from localiser import Localiser
from map_agent import MapAgent
from replay_log import load_events, replay

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD_M = 0.2


def align(reference: np.ndarray, orb: np.ndarray) -> np.ndarray:
    """``reference`` (n, 3) x, y, yaw rotated and moved so its first pose is ``orb``'s first."""
    turn = orb[0, 2] - reference[0, 2]
    c, s = math.cos(turn), math.sin(turn)
    rotation = np.array([[c, -s], [s, c]])
    xy = (reference[:, :2] - reference[0, :2]) @ rotation.T + orb[0, :2]
    yaw = (reference[:, 2] + turn + math.pi) % (2 * math.pi) - math.pi
    return np.column_stack([xy, yaw])


def slide(out, setup, ticks, orb, reference, distance, events, args) -> None:
    """A compact figure for a slide: the top-down plot and the distance over ticks, the tick
    ``args.jump_tick`` marked as a wrong relocalisation (the size of its jump is the distance
    between the estimates on that tick), the ticks ORB-SLAM3 was not OK shaded. Default: the
    accepted relocalisation after which the ORB estimate moved furthest in one tick."""
    j = args.jump_tick
    if j is None:
        accepted = [t for t, e in enumerate(events) if t and e["relocalisation"]["accepted"]]
        steps = {t: float(np.hypot(*(orb[t, :2] - orb[t - 1, :2]))) for t in accepted}
        if not steps:
            raise SystemExit("no accepted relocalisation to mark: give --jump-tick")
        j = max(steps, key=steps.get)
    jump = float(distance[j])
    label = f"wrong relocalisation, {jump:.1f} m jump"
    lost = np.array([e["orb_state"] != "OK" for e in events])
    with plt.rc_context({"font.size": 12}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1.1, 1])
        left.plot(*reference[:, :2].T, c="tab:cyan", lw=1.5, label="map agent localiser")
        left.plot(*orb[:, :2].T, c="tab:pink", lw=1.5, label="ORB estimate")
        left.plot(*orb[0, :2], "ks", ms=7, label="spawn")
        if setup["goal"] is not None:
            left.plot(
                *setup["goal"]["pose_xyyaw_rad"][:2], "*", c="gold", mec="k", ms=16, label="goal"
            )
        left.plot(*orb[j, :2], "o", mfc="none", mec="red", ms=11, mew=2, label="jump")
        left.annotate(
            label,
            xy=orb[j, :2],
            xytext=(0.04, 0.9),
            textcoords="axes fraction",
            color="red",
            arrowprops={"arrowstyle": "->", "color": "red", "lw": 2},
        )
        left.set_aspect("equal")
        left.set_xlabel("x (m)")
        left.set_ylabel("y (m)")
        left.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=12, ncol=3, frameon=False
        )
        right.plot(ticks, distance, c="k", lw=1.5)
        right.axhline(args.threshold, c="r", ls=":", lw=1.5)
        right.text(
            ticks[-1], args.threshold, f"{args.threshold} m ", ha="right", va="bottom", c="r"
        )
        edges = np.flatnonzero(np.diff(np.r_[0, lost, 0]))
        for lo, hi in zip(edges[::2], edges[1::2], strict=True):
            right.axvspan(lo - 0.5, hi - 0.5, color="0.8", lw=0)
        right.axvline(j, c="red", lw=1.5)
        right.plot(j, distance[j], "o", mfc="none", mec="red", ms=11, mew=2)
        right.set_xlabel("tick")
        right.set_ylabel("distance between estimates (m)")
        right.set_xlim(0, ticks[-1])
        right.set_ylim(bottom=0)
        fig.tight_layout()
        fig.savefig(out, dpi=200)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log", type=Path, required=True, help="a run log of orb_map_agent.py")
    parser.add_argument("--data", type=Path, default=None, help="the exploration data")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=THRESHOLD_M, help="metres")
    parser.add_argument("--slide", action="store_true", help="also save runlog_slide.png")
    parser.add_argument(
        "--jump-tick", type=int, default=None, help="the tick --slide marks (default: see slide)"
    )
    args = parser.parse_args(argv)
    log = args.log if args.log.is_absolute() else ROOT / args.log
    setup = json.loads((log / "setup.json").read_text())
    data = args.data or Path(setup["keyframes_file"]).parent
    data = data if data.is_absolute() else ROOT / data
    out = args.out or ROOT / "results" / "orbslam" / "eval" / "runlog" / log.name
    out.mkdir(parents=True, exist_ok=True)

    events = load_events(log)
    agent = MapAgent(data)
    localiser = Localiser(agent.store, agent.camera, agent.floor, motion=agent.motion)
    rows = replay(events, log, localiser, 0.0)
    orb = np.array([e["estimated_pose_xyyaw_rad"] for e in events])
    reference = align(np.array([[r["x"], r["y"], r["yaw"]] for r in rows]), orb)
    distance = np.hypot(*(reference[:, :2] - orb[:, :2]).T)
    ticks = np.arange(len(events))

    reloc = [e["relocalisation"] for e in events]
    accepted = np.array([r["attempted"] and r["accepted"] for r in reloc])
    refused = np.array([r["attempted"] and not r["accepted"] for r in reloc])
    rejected = np.array([e["fix_status"] == "rejected" for e in events])
    over = np.where(distance > args.threshold)[0]
    first = int(over[0]) if len(over) else None

    suffix = setup["atlas_suffix"] or "(default)"
    states = [e["orb_state"] for e in events]
    print(f"{log.name}: {len(events)} ticks on {data.name}, atlas {suffix}")
    print(
        f"relocalisations accepted {int(accepted.sum())}, attempted and refused "
        f"{int(refused.sum())}; fixes rejected by the gating {int(rejected.sum())}; ORB states "
        f"{ {s: states.count(s) for s in sorted(set(states))} }"
    )
    print(
        f"distance between the estimates: median {np.median(distance):.3f} m, "
        f"max {distance.max():.3f} m at tick {int(distance.argmax())}"
    )
    if first is None:
        print(f"the estimates stay within {args.threshold} m")
    else:
        e = events[first]
        before = [t for t in ticks[:first] if accepted[t] or rejected[t]]
        print(
            f"first more than {args.threshold} m apart: tick {first} of {len(events)} "
            f"({e['controller_mode']}, action {e['returned_action']}): ORB estimate "
            f"({orb[first, 0]:.2f}, {orb[first, 1]:.2f}), reference ({reference[first, 0]:.2f}, "
            f"{reference[first, 1]:.2f}), {distance[first]:.2f} m apart"
        )
        print(
            f"  ORB-SLAM3 there: state {e['orb_state']}, pose from {e['pose_source']}, "
            f"{e['tracked_points']} points, map {e['orb_map_id']}, fix {e['fix_status']}; "
            f"last relocalisation/rejection before it: "
            f"{'none' if not before else f'tick {before[-1]}'}"
        )

    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.1, 1])
    top = fig.add_subplot(grid[:, 0])
    top.plot(*reference[:, :2].T, "-", c="tab:cyan", lw=1.2, label="map agent localiser (aligned)")
    top.plot(*orb[:, :2].T, "-", c="tab:pink", lw=1.2, label="ORB estimate")
    top.plot(*orb[0, :2], "ks", ms=7, label="spawn")
    top.plot(*orb[accepted, :2].T, "^", c="tab:green", ms=7, label="relocalised (accepted)")
    top.plot(*orb[refused, :2].T, "x", c="0.5", ms=5, label="relocalisation refused")
    top.plot(*orb[rejected, :2].T, "x", c="red", ms=9, label="fix rejected")
    if setup["goal"] is not None:
        gx, gy, gyaw = setup["goal"]["pose_xyyaw_rad"]
        top.plot(gx, gy, "*", c="gold", mec="k", ms=18, label="goal")
        top.arrow(gx, gy, 0.25 * math.cos(gyaw), 0.25 * math.sin(gyaw), color="k", width=0.01)
    if first is not None:
        top.plot(*orb[first, :2], "o", mfc="none", mec="k", ms=14, mew=2, label=f"tick {first}")
    top.set_aspect("equal")
    top.legend(fontsize=8, loc="best")
    top.set_title(f"{log.name}: top-down, aligned at the spawn")
    for i, name in enumerate(("x (m)", "y (m)")):
        ax = fig.add_subplot(grid[i, 1])
        ax.plot(ticks, reference[:, i], c="tab:cyan", lw=1)
        ax.plot(ticks, orb[:, i], c="tab:pink", lw=1)
        ax.set_ylabel(name)
    ax = fig.add_subplot(grid[2, 1])
    ax.plot(ticks, distance, c="k", lw=1)
    ax.axhline(args.threshold, c="r", ls=":", lw=1)
    for mask, colour, marker in (
        (accepted, "tab:green", "^"),
        (refused, "0.5", "|"),
        (rejected, "red", "x"),
    ):
        ax.plot(ticks[mask], np.zeros(mask.sum()), marker, c=colour, ms=6)
    if first is not None:
        ax.axvline(first, c="k", lw=1)
    ax.set_ylabel("distance (m)")
    ax.set_xlabel("tick")
    fig.tight_layout()
    fig.savefig(out / "runlog.png", dpi=130)
    print(f"saved {out / 'runlog.png'}")
    if args.slide:
        slide(out / "runlog_slide.png", setup, ticks, orb, reference, distance, events, args)
        print(f"saved {out / 'runlog_slide.png'}")


if __name__ == "__main__":
    main()
