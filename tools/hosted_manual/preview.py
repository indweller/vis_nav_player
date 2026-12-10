"""Render a validated historical map and route without rebuilding or writing its caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geometry import OCCUPIED_LOG_ODDS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = "C_manual_20261208T042300Z_f3c68b04"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, required=True, help="historical reference archive"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/hosted_manual/preview")
    args = parser.parse_args(argv)
    ref = args.reference.resolve()
    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite preview: {out}")
    geo = ref / "results/41x41_geometry_improvements"
    manifest = json.loads((geo / "execution_manifest.json").read_text())
    if manifest["head"] != "18d0bc18a57fe432d87d2f221fcbdff814c6f884":
        raise RuntimeError("Unexpected map source commit")
    if manifest["challenge"] != "fa948e96c322":
        raise RuntimeError("Unexpected challenge identity")
    paths = {"C/map_graph.npz": geo / "C/map_graph.npz", "C/graph.npz": geo / "C/graph.npz"}
    for name, path in paths.items():
        if digest(path) != manifest["artifacts"][name]["sha256"]:
            raise RuntimeError(f"Invalid artifact hash: {name}")
    run = ref / "results/41x41_hosted_development_runs/runs" / DEFAULT_RUN
    run_meta = json.loads((run / "run_manifest.json").read_text())
    if run_meta["challenge_id"] != "fa948e96c322":
        raise RuntimeError("Historical goal belongs to another challenge")
    goal = np.asarray(json.loads((run / "completion.json").read_text())["estimated_goal"], float)
    with np.load(paths["C/map_graph.npz"]) as data:
        grid, origin, res = data["log_odds"].copy(), data["origin"].copy(), float(data["res"])
        trajectories = [data[f"poses_{i}"].copy() for i in range(3)]
    with np.load(paths["C/graph.npz"]) as data:
        route = data["waypoints"].copy()
    if grid.shape != (318, 318) or not math.isclose(res, 0.05):
        raise RuntimeError("Unexpected grid geometry")
    if [len(t) for t in trajectories] != [6943, 8318, 11832]:
        raise RuntimeError("Unexpected exploration trajectory counts")
    if not np.allclose(route[-1], goal, atol=1e-8):
        raise RuntimeError("Historical goal and saved planned route disagree")
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "occupancy_grid.npz", log_odds=grid, origin=origin, res=res)
    np.savez_compressed(
        out / "exploration_trajectories.npz",
        **{f"route_{i}": t for i, t in enumerate(trajectories)},
    )
    (out / "planned_route.json").write_text(
        json.dumps({"waypoints_xyyaw_rad": route.tolist()}, indent=2) + "\n"
    )
    (out / "goal_pose.json").write_text(
        json.dumps({"pose_xyyaw_rad": goal.tolist(), "source_run": DEFAULT_RUN}, indent=2) + "\n"
    )
    extent = (
        origin[0],
        origin[0] + grid.shape[1] * res,
        origin[1],
        origin[1] + grid.shape[0] * res,
    )
    for include_route, name in ((False, "occupancy_map.png"), (True, "map_and_route.png")):
        fig, ax = plt.subplots(figsize=(10, 10), layout="constrained")
        ax.imshow(
            grid >= OCCUPIED_LOG_ODDS,
            origin="lower",
            extent=extent,
            cmap="Greys",
            interpolation="nearest",
        )
        if include_route:
            for i, t in enumerate(trajectories):
                ax.plot(t[:, 0], t[:, 1], lw=0.7, alpha=0.55, label=f"exploration {i}")
            ax.plot(route[:, 0], route[:, 1], color="magenta", lw=2.0, label="planned route")
            for label, pose, color in (
                ("start", route[0], "limegreen"),
                ("estimated goal", goal, "gold"),
            ):
                ax.scatter(*pose[:2], c=color, edgecolors="black", s=55, zorder=6, label=label)
                ax.arrow(
                    pose[0],
                    pose[1],
                    0.3 * math.cos(pose[2]),
                    0.3 * math.sin(pose[2]),
                    color=color,
                    width=0.025,
                    zorder=6,
                )
            ax.legend(loc="upper right", fontsize=8)
        ax.set_aspect("equal")
        ax.set(
            xlabel="map x (m)",
            ylabel="map y (m)",
            title="Historical 41×41 map: wall hits; unmarked cells are unknown",
        )
        fig.savefig(out / name, dpi=160)
        plt.close(fig)
    output_files = sorted(p for p in out.iterdir() if p.is_file())
    result = {
        "challenge_id": "fa948e96c322",
        "source_commit": manifest["head"],
        "goal_source_run": DEFAULT_RUN,
        "source_sha256": {name: digest(path) for name, path in paths.items()},
        "output_sha256": {p.name: digest(p) for p in output_files},
        "route_count": len(route),
        "grid_shape": list(grid.shape),
        "origin": origin.tolist(),
        "resolution_m": res,
        "classification": "hit-only; cells without a wall hit are unknown",
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"directory": str(out), **result}, indent=2))


if __name__ == "__main__":
    main()
