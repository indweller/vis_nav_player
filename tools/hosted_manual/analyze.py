"""Summarize a recorded manual-control episode offline; never contacts the server."""

from __future__ import annotations

import argparse
import json
import statistics
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def analyze(run):
    manifest = (
        json.loads((run / "run_manifest.json").read_text())
        if (run / "run_manifest.json").is_file()
        else {}
    )
    events = []
    corrupt = 0
    for line in (run / "events.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            corrupt += 1
            continue
        if row.get("event") == "observation":
            events.append(row)
    result = (
        json.loads((run / "completion.json").read_text())
        if (run / "completion.json").exists()
        else None
    )
    status = (
        json.loads((run / "logging_status.json").read_text())
        if (run / "logging_status.json").exists()
        else None
    )
    actions = Counter(row["returned_action"] for row in events if row.get("repeat", 1) > 0)
    manual = Counter(
        row["returned_action"]
        for row in events
        if row.get("operator_mode") == "manual" and row.get("repeat", 1) > 0
    )
    history = None if result is None else result.get("operator_history")
    intervals = []
    active = None
    for event in events:
        mode = event.get("operator_mode")
        if mode == "manual" and active is None:
            active = {
                "start_step": event.get("index"),
                "start_monotonic_s": event.get("monotonic_s"),
            }
        elif mode != "manual" and active is not None:
            active.update(end_step=event.get("index"), end_monotonic_s=event.get("monotonic_s"))
            intervals.append(active)
            active = None
    if active is not None:
        active.update(end_step=None, end_monotonic_s=None)
        intervals.append(active)
    sdk_result = (result or {}).get("result") or {}
    durations = sorted(float(e["act_ms"]) for e in events if e.get("act_ms") is not None)
    has_ownership = any("operator_mode" in row for row in events)
    intervened = bool(manual or (history and any(x[0] == "manual" for x in history)))
    if not intervened:
        complete = (
            result is not None
            and status is not None
            and not status.get("dropped")
            and not status.get("errors")
            and not status.get("writer_alive")
            and not corrupt
        )
        if not complete or (not has_ownership and history is None):
            intervened = None
    return {
        "run": str(run.resolve()),
        "map": manifest.get("map", "scipy") if manifest else "unverified",
        "challenge_id": manifest.get("challenge_id"),
        "records": len(events),
        "act_ms_median": statistics.median(durations) if durations else None,
        "act_ms_p95": durations[min(len(durations) - 1, int(0.95 * len(durations)))]
        if durations
        else None,
        "observation_duration_s": (events[-1]["monotonic_s"] - events[0]["monotonic_s"])
        if len(events) > 1
        and events[0].get("monotonic_s") is not None
        and events[-1].get("monotonic_s") is not None
        else None,
        "corrupt_lines": corrupt,
        "recorded_actions": dict(actions),
        "manual_actions": dict(manual),
        "manual_intervention": intervened,
        "manual_intervals": intervals,
        "operator_history": history,
        "sdk_result": {
            "tier": sdk_result.get("goal_tier"),
            "points": sdk_result.get("points"),
            "max_points": sdk_result.get("max_points"),
            "spl": sdk_result.get("spl"),
            "navigation_steps": sdk_result.get("nav_steps"),
            "distance_error_m": (sdk_result.get("arrival") or {}).get("distance_m"),
            "heading_error_deg": (sdk_result.get("arrival") or {}).get("heading_deg"),
        },
        "localization_status": dict(Counter(str(e.get("localization_status")) for e in events)),
        "lost_observations": sum(bool(e.get("lost")) for e in events),
        "wall_guard_observations": sum(bool(e.get("wall_guard")) for e in events),
        "replans": dict(Counter(e["replan"] for e in events if e.get("replan"))),
        "max_recovery_count": max((e.get("recovery_count") or 0 for e in events), default=0),
        "recovery_events": events[-1].get("recovery_events", []) if events else [],
        "hold_records": sum(e.get("operator_mode") == "hold" for e in events),
        "last_estimated_pose": events[-1].get("estimated_pose_xyyaw_rad") if events else None,
        "estimated_goal": events[-1].get("estimated_goal_xyyaw_rad") if events else None,
        "completion": result,
        "logging_status": status,
        "warning": "Unscored, incomplete or missing telemetry must not be treated as successful.",
    }


def trajectory_figure(run, output):
    if not (run / "data/map_graph.npz").is_file() or not (run / "events.jsonl").is_file():
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with np.load(run / "data/map_graph.npz") as grid:
        occupancy, origin, res = grid["log_odds"] >= 2.0, grid["origin"], float(grid["res"])
    events = []
    for line in (run / "events.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
            if row.get("event") == "observation":
                events.append(row)
        except json.JSONDecodeError:
            continue
    if not events:
        return None
    poses = [e["estimated_pose_xyyaw_rad"] for e in events if e.get("estimated_pose_xyyaw_rad")]
    plans = [e["path"] for e in events if e.get("path")]
    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    extent = [
        origin[0],
        origin[0] + occupancy.shape[1] * res,
        origin[1],
        origin[1] + occupancy.shape[0] * res,
    ]
    ax.imshow(occupancy, origin="lower", extent=extent, cmap="Greys", interpolation="nearest")
    for i, path in enumerate(plans):
        p = np.asarray(path)
        ax.plot(
            p[:, 0],
            p[:, 1],
            color="magenta",
            alpha=0.9 if i == len(plans) - 1 else 0.2,
            label="latest planned route" if i == len(plans) - 1 else None,
        )
    if poses:
        p = np.asarray(poses)
        ax.plot(p[:, 0], p[:, 1], color="darkorange", label="estimated travel")
    ax.set(
        xlabel="map x (m)",
        ylabel="map y (m)",
        title="Estimated navigation; map cells are wall hits",
    )
    ax.set_aspect("equal")
    if plans or poses:
        ax.legend()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return str(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--latest", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--map", choices=("scipy", "gtsam"), default="scipy")
    parser.add_argument("--challenge", choices=("practice", "actual"), default="practice")
    args = parser.parse_args(argv)
    if args.challenge == "actual" and args.map != "gtsam":
        parser.error("actual challenge requires --map gtsam")
    if args.latest:
        base = Path(__file__).resolve().parents[2] / "results/41x41_hosted_development_runs/runs"
        runs = sorted(
            path
            for path in base.glob(
                "recovery_actual_gtsam_manual_*"
                if args.challenge == "actual"
                else "recovery_gtsam_manual_*"
                if args.map == "gtsam"
                else "recovery_manual_*"
            )
            if (path / "run_manifest.json").is_file()
        )
        if not runs:
            raise SystemExit("No recorded manual recovery run exists.")
        run = runs[-1]
        if not (run / "events.jsonl").is_file():
            raise SystemExit(f"Most recent manual run has no event log: {run}")
    else:
        run = args.run.resolve()
        manifest = json.loads((run / "run_manifest.json").read_text())
        saved_map = manifest.get("map", "scipy")
        if saved_map != args.map:
            raise SystemExit(f"Run map is {saved_map!r}, not {args.map!r}")
        if manifest.get("challenge", "practice") != args.challenge:
            raise SystemExit("Run challenge does not match request")
    output = args.output
    if output is None:
        directory = (
            run / "analysis" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
        )
        directory.mkdir(parents=True, exist_ok=False)
        output = directory / "summary.json"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    summary = analyze(run)
    summary["trajectory_figure"] = trajectory_figure(
        run, output.with_name(output.stem + "_trajectory.png")
    )
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Analysis: {output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
