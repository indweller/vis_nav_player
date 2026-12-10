"""Recreate presentation figures from checked-in, authorized derived evidence."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
EX = ROOT / "artifacts/exports"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def save(fig, name, vector=False):
    fig.savefig(OUT / f"{name}.png", dpi=240, bbox_inches="tight")
    if vector:
        svg = OUT / f"{name}.svg"
        fig.savefig(svg, bbox_inches="tight")
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def grid(ax, profile="actual_gtsam"):
    with np.load(EX / profile / "occupancy_grid.npz") as z:
        cells, origin, res = z["log_odds"], z["origin"], float(z["res"])
    h, w = cells.shape
    ax.imshow(
        cells >= 2.0,
        origin="lower",
        extent=[origin[0], origin[0] + w * res, origin[1], origin[1] + h * res],
        cmap="Greys",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        alpha=0.75,
    )
    occupied_y, occupied_x = np.nonzero(cells >= 2.0)
    if len(occupied_x):
        ax.set_xlim(
            origin[0] + occupied_x.min() * res - 0.7, origin[0] + occupied_x.max() * res + 0.7
        )
        ax.set_ylim(
            origin[1] + occupied_y.min() * res - 0.7, origin[1] + occupied_y.max() * res + 0.7
        )
    ax.set(xlabel="Map x (m)", ylabel="Map y (m)")
    ax.set_aspect("equal")


def data(name):
    return json.loads((EX / "actual_gtsam" / name).read_text())


route = np.array(data("planned_route.json")["waypoints_xyyaw_rad"])
events = [
    json.loads(x)
    for x in (ROOT / "docs/evidence/actual_observations.jsonl").read_text().splitlines()
]
poses = np.array([e["estimated_pose_xyyaw_rad"] for e in events])
with np.load(EX / "actual_gtsam" / "exploration_trajectories.npz") as z:
    traj = [z[k] for k in sorted(z.files)]

fig, ax = plt.subplots(figsize=(14, 5))
ax.axis("off")
ax.set_xlim(0, 14)
ax.set_ylim(0, 5)
boxes = [
    (0.2, 3.5, "Exploration\nimages", "Offline"),
    (2.4, 3.5, "Visual odometry\n+ features", "Offline"),
    (4.7, 3.5, "Loop closures\n+ pose graph", "Offline"),
    (7, 3.5, "GTSAM / SciPy\noptimization", "Offline"),
    (9.3, 3.5, "Occupancy +\nplace graph", "Offline"),
    (11.6, 3.5, "Goal photos\n+ localization", "Offline"),
    (9.3, 1, "Dijkstra route\n+ waypoints", "Online"),
    (6.5, 1, "Recovery C\nlocalization + control", "Online"),
    (3.5, 1, "Visual homing\n+ CHECKIN", "Online"),
]
for x, y, label, phase in boxes:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            1.9,
            1,
            boxstyle="round,pad=0.12",
            facecolor="#e7f1fb" if phase == "Offline" else "#e7f6ec",
            edgecolor="#34688b",
            linewidth=1.2,
        )
    )
    ax.text(x + 0.95, y + 0.5, label, ha="center", va="center", fontsize=10, weight="medium")
for x1, y1, x2, y2 in [
    (2.1, 4, 2.4, 4),
    (4.3, 4, 4.7, 4),
    (6.6, 4, 7, 4),
    (8.9, 4, 9.3, 4),
    (11.2, 4, 11.6, 4),
    (12.55, 3.5, 11.2, 2),
    (9.3, 1.5, 8.4, 1.5),
    (6.5, 1.5, 5.4, 1.5),
]:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#546879"},
    )
ax.text(0.2, 4.75, "OFFLINE RECONSTRUCTION", color="#345b86", weight="bold")
ax.text(0.2, 2.5, "ONLINE NAVIGATION", color="#2c7950", weight="bold")
save(fig, "01_architecture", True)

fig, ax = plt.subplots(figsize=(9, 8))
grid(ax)
for t, c in zip(traj, ["#0072B2", "#D55E00", "#009E73"], strict=True):
    ax.plot(t[:, 0], t[:, 1], lw=1.3, color=c, label=f"Exploration {len(ax.lines) + 1}")
ax.set_title("Actual challenge: optimized exploration trajectories")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), framealpha=0.95)
save(fig, "02_actual_reconstruction")

fig, ax = plt.subplots(figsize=(9, 8))
grid(ax)
ax.plot(route[:, 0], route[:, 1], color="#0072B2", lw=2, label="Initial planned route · 14.439 m")
ax.scatter(*route[0, :2], c="#009E73", s=80, zorder=3, label="Start")
ax.scatter(*route[-1, :2], c="#D55E00", marker="*", s=160, zorder=3, label="Estimated goal")
ax.set_title("Actual challenge: offline Dijkstra route")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
save(fig, "03_actual_plan")

fig, ax = plt.subplots(figsize=(9, 8))
grid(ax)
ax.plot(route[:, 0], route[:, 1], color="#0072B2", ls="--", lw=1.5, label="Initial offline plan")
ax.plot(poses[:, 0], poses[:, 1], color="#D55E00", lw=1.8, label="Estimated traveled path")
rp = np.array(
    [e["estimated_pose_xyyaw_rad"] for e in events if e.get("replan") and e["replan"] != "initial"]
)
if len(rp):
    ax.scatter(rp[:, 0], rp[:, 1], marker="x", s=50, color="#7b3294", label="Replan")
ax.scatter(*poses[0, :2], c="#009E73", s=65, label="Start")
ax.scatter(*poses[-1, :2], c="#D55E00", s=60, marker="s", label="Final estimate")
ax.scatter(*route[-1, :2], c="#111111", marker="*", s=140, label="Estimated goal")
ax.set_title("Actual hosted run: plan and estimated trajectory")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
save(fig, "04_actual_hosted_trajectory")

fig, (camera, ax) = plt.subplots(1, 2, figsize=(13, 6))
camera.imshow(plt.imread(ROOT / "docs/fixtures/actual_camera_000400.png"))
camera.set_title("Recorded camera observation · step 400")
camera.axis("off")
grid(ax)
ax.plot(route[:, 0], route[:, 1], ls="--", color="#0072B2", label="Initial plan")
ax.plot(poses[:401, 0], poses[:401, 1], color="#D55E00", label="Estimated path to step 400")
ax.scatter(*poses[400, :2], c="#D55E00", s=100, marker="^", label="Robot estimate")
ax.scatter(*route[-1, :2], c="black", marker="*", s=100, label="Estimated goal")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
ax.set_title("Synchronized telemetry reconstruction")
save(fig, "05_actual_camera_dashboard")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
labels = ["Practice\nSciPy", "Practice\nGTSAM 5", "Practice\nGTSAM 6*", "Actual\nGTSAM"]
colors = ["#7f8c8d", "#0072B2", "#56B4E9", "#D55E00"]
vals = [[741, 646, 677, 980], [4.699, 4.749, 3.109, 2.9607], [4.07, 2.70, 3.37, 5.2287]]
for ax, ys, title in zip(
    axes, vals, ["Navigation steps", "Position error (cm)", "Heading error (degrees)"], strict=True
):
    bars = ax.bar(labels, ys, color=colors)
    ax.set_title(title)
    ax.bar_label(bars, fmt="%.2f" if title != "Navigation steps" else "%.0f", padding=3, fontsize=9)
    ax.set_ylim(0, max(ys) * 1.2)
    ax.tick_params(axis="x", labelsize=9)
fig.suptitle("Hosted results · all 10/10 · *54 manual actions", weight="bold")
save(fig, "06_results")

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, profile, title in zip(
    axes,
    ["practice_scipy", "practice_gtsam"],
    ["Practice · SciPy", "Practice · GTSAM"],
    strict=True,
):
    grid(ax, profile)
    with np.load(EX / profile / "exploration_trajectories.npz") as z:
        for key, c in zip(sorted(z.files), ["#0072B2", "#D55E00", "#009E73"], strict=True):
            t = z[key]
            ax.plot(t[:, 0], t[:, 1], color=c, lw=0.8)
    ax.set_title(title)
fig.suptitle("Different reconstructions; not a controlled navigation-speed comparison")
save(fig, "07_practice_maps")
