"""Offline analysis of one manually launched run; never contacts the SDK server."""

import argparse
import csv
import json
import math
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def private_data_path(run, manifest):
    """Resolve historical manifests after a workspace move without rewriting evidence."""
    direct = run / "data"
    if direct.is_dir():
        return direct
    recorded = Path(manifest["private_data"])
    parts = recorded.parts
    for index, name in enumerate(parts):
        if name == "results" and parts[index + 1 : index + 2] == ("41x41_hosted_development_runs",):
            candidate = Path(__file__).resolve().parents[2].joinpath(*parts[index:])
            if candidate.is_dir():
                return candidate
    if recorded.is_dir():
        return recorded
    raise FileNotFoundError(f"Private data from historical manifest is unavailable: {recorded}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("recovery",))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--latest", action="store_true")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="also rerun the offline localizer when all frames are present",
    )
    args = parser.parse_args(argv)
    base = Path.cwd() / "results/41x41_hosted_development_runs/runs"
    if args.latest:
        choices = []
        for p in base.glob(f"{args.variant}_manual_*"):
            if (p / "run_manifest.json").exists():
                choices.append(p)
        if not choices:
            raise SystemExit("No matching manually launched run exists.")
        run = max(choices, key=lambda p: p.name)
    else:
        run = args.run.resolve()
    manifest = json.loads((run / "run_manifest.json").read_text())
    if manifest["variant"] != args.variant:
        raise SystemExit("Run variant does not match request.")
    output = (
        run
        / "analysis"
        / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )
    output.mkdir(parents=True, exist_ok=False)
    events_path = run / "events.jsonl"
    events = []
    corrupt = 0
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                corrupt += 1
                continue
            if event.get("event") == "observation":
                events.append(event)
    status = (
        json.loads((run / "logging_status.json").read_text())
        if (run / "logging_status.json").exists()
        else None
    )
    completion = (
        json.loads((run / "completion.json").read_text())
        if (run / "completion.json").exists()
        else None
    )
    sequences = [e["sequence"] for e in events]
    complete = bool(
        events
        and status
        and not status["dropped"]
        and not status["errors"]
        and not status["writer_alive"]
        and sequences == list(range(len(events)))
        and all("image" in e and (run / e["image"]).is_file() for e in events)
        and not corrupt
    )
    result = {
        "run": str(run),
        "variant": args.variant,
        "events": len(events),
        "complete_frame_log": complete,
        "corrupt_lines": corrupt,
        "logging_status": status,
        "completion": completion,
        "offline_replay": "not requested",
        "ground_truth_available": False,
        "warning": "Occupancy intersections do not establish physical collisions.",
    }
    if events:
        result["actions"] = dict(Counter(e.get("returned_action", "unknown") for e in events))
        result["localization_status"] = dict(
            Counter(e.get("localization_status") or "none" for e in events)
        )
        result["lost_observations"] = sum(bool(e.get("lost")) for e in events)
        result["wall_guard_observations"] = sum(bool(e.get("wall_guard")) for e in events)
        result["homing_observations"] = sum(bool(e.get("homing")) for e in events)
        result["recovery_events"] = events[-1].get("recovery_events", [])
        result["unresolved_stall"] = events[-1].get("checkin_reason") == "unresolved_stall"
        result["replanning_reasons"] = dict(Counter(e["replan"] for e in events if e.get("replan")))
        result["retry_attempts"] = sum(bool(e.get("retry_trace")) for e in events)
        result["retries_accepted"] = sum(
            bool((e.get("retry_trace") or {}).get("accepted")) for e in events
        )
        durations = [e["act_ms"] for e in events if e.get("act_ms") is not None]
        if durations:
            result["act_ms_median"] = float(np.median(durations))
            result["act_ms_p95"] = float(np.percentile(durations, 95))
        pose = events[-1].get("estimated_pose_xyyaw_rad")
        goal = events[-1].get("estimated_goal_xyyaw_rad")
        if pose is not None and goal is not None:
            result["estimated_final_goal_distance_m"] = math.hypot(
                pose[0] - goal[0], pose[1] - goal[1]
            )
        result["last_steps_left"] = events[-1].get("steps_left")
    if events:
        with (output / "timeline.csv").open("w", newline="") as f:
            fields = (
                "index",
                "steps_left",
                "returned_action",
                "controller_mode",
                "sigma_m",
                "lost",
                "jump_m",
                "vo_source",
                "localization_status",
                "rejected",
                "replan",
                "wall_guard",
                "homing",
                "homing_steps",
                "stall_forwards",
                "recovery_count",
                "grey_diff",
                "act_ms",
            )
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(events)
        grid_path = private_data_path(run, manifest) / "map_graph.npz"
        with np.load(grid_path) as z:
            occupied = z["log_odds"] >= 2.0
            origin = z["origin"]
            res = float(z["res"])
        high = origin + np.array(occupied.shape[::-1]) * res
        fig, axes = plt.subplots(2, 1, figsize=(11, 12), layout="constrained")
        ax = axes[0]
        ax.imshow(
            occupied,
            origin="lower",
            extent=[origin[0], high[0], origin[1], high[1]],
            cmap="Greys",
            interpolation="nearest",
        )
        xy = np.array(
            [
                e["estimated_pose_xyyaw_rad"][:2]
                for e in events
                if e.get("estimated_pose_xyyaw_rad") is not None
            ]
        )
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], color="#bf19bc", lw=1.7, label="estimated trajectory")
        for e in events:
            if e.get("path"):
                path = np.asarray(e["path"])
                ax.plot(path[:, 0], path[:, 1], color="#0876c9", alpha=0.25, lw=0.8)
        for flag, color in [("lost", "#ff7900"), ("wall_guard", "#ff0000")]:
            pts = [
                e["estimated_pose_xyyaw_rad"][:2]
                for e in events
                if e.get(flag) and e.get("estimated_pose_xyyaw_rad")
            ]
            if pts:
                p = np.asarray(pts)
                ax.scatter(p[:, 0], p[:, 1], s=12, c=color, label=flag)
        ax.set_aspect("equal")
        ax.legend(loc="best")
        ax.set_xlabel("map x (m)")
        ax.set_ylabel("map y (m)")
        ax = axes[1]
        steps = [e["index"] for e in events]
        ax.plot(steps, [e.get("sigma_m") or 0 for e in events], label="sigma (m)")
        for flag, color in [("lost", "#ff7900"), ("wall_guard", "#ff0000"), ("homing", "#a719bf")]:
            ax.scatter(
                [e["index"] for e in events if e.get(flag)],
                [0] * sum(bool(e.get(flag)) for e in events),
                s=8,
                c=color,
                label=flag,
            )
        ax.set_xlabel("observation step")
        ax.set_ylabel("localization sigma")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.savefig(output / "trajectory_and_timeline.png", dpi=150)
        plt.close(fig)
    if args.replay and complete:
        import frozen_map
        import geometry
        import localiser
        import mapping
        import replay_log

        data = private_data_path(run, manifest)
        routes = mapping.load_routes(data)
        floor = geometry.FloorMask.load(Path.cwd() / "data/floor_mask.npz")
        store = frozen_map.load(data / "map_graph.npz", routes, floor)
        store.sift.directory = output / "scratch_sidecars"
        motion = json.loads((data / "motion.json").read_text())
        motion.pop("fingerprint", None)
        camera = geometry.Camera(
            {**geometry.CAMERA, "cy": geometry.CAMERA["cy"] + mapping.HORIZON_SHIFT_PX}
        )
        loc = localiser.Localiser(store, camera, floor, motion=motion)
        rows = replay_log.replay(events, run, loc, replay_log.CONTACT_DIFF)
        if rows:
            with (output / "offline_replay.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            result["near_identical_after_forward"] = len(
                replay_log.contacts(rows, replay_log.CONTACT_DIFF)
            )
            result["near_identical_caveat"] = (
                "Frames alone cannot distinguish a contact from a delayed or dropped action."
            )
        result["offline_replay"] = "completed"
    elif args.replay:
        result["offline_replay"] = "not run: incomplete or unavailable observation images"
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Run: {run}\nAnalysis: {output}\n"
        f"Observation records: {len(events)}; complete frames: {complete}"
    )
    if not complete:
        print("Warning: partial or missing telemetry; no full replay is claimed.")


if __name__ == "__main__":
    main()
