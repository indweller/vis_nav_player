"""
Are the exported frame poses consistent with the keyframes of the map (orbslam_nav/build_map.py)?

    uv run source/eval/eval_orb_consistency.py
    uv run source/eval/eval_orb_consistency.py --data data/eval/7

One SE(3) fit (no scale, true z = 0) of the final keyframes' camera centres to their true
positions, and with that same fit the horizontal residual (m) of (a) the keyframes and (b) every
exported frame pose, as percentiles: all frames, by route, and by distance in frames to the nearest
final keyframe of the route (the frame's reference keyframe is not saved, so this stands in for
"is its reference keyframe still in the map": a keyframe's own frame, within NEAR_FRAMES, farther).
The frames are saved as planar poses, so their camera centres are rebuilt from them with the
vertical coordinate of the keyframes' median (the check that this loses nothing is printed).
Then, without any fit, the local consistency: for frames within NEAR_FRAMES of a keyframe, the
difference between the map's distance to that keyframe and the true one.

Writes <results>/frame_vs_kf.png: residual against the frame's index in the recording.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from eval_orb_map import DEFAULT, rigid, truth_of
from orbslam_nav.build_map import frame_of, map_path
from orbslam_nav.frames import origin

NEAR_FRAMES = 5
PERCENTILES = (50, 90, 99, 100)
OUT = Path("results") / "orbslam" / "eval" / "10" / "frame_vs_kf.png"


def table(name: str, error: np.ndarray) -> None:
    p = np.percentile(error, PERCENTILES) if len(error) else [np.nan] * len(PERCENTILES)
    cells = "".join(f"{v:>8.3f}" for v in p)
    print(f"  {name:<34}{len(error):>7}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=Path(DEFAULT))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with np.load(map_path(args.data)) as saved:
        arrays = {k: saved[k] for k in saved.files}
    kf_time, kf_tcw, kf_map = arrays["kf_time"], arrays["kf_tcw"], arrays["kf_map"]
    main_map = kf_map[int(np.argmin(kf_time))]
    keep = kf_map == main_map
    truth = truth_of(args.data)
    lengths = arrays["lengths"]

    def true_xy(times):
        route, index = frame_of(times, lengths)
        return np.array([truth[r][i][:2] for r, i in zip(route, index, strict=True)]), route, index

    kf_true, kf_route, kf_index = true_xy(kf_time[keep])
    tcw = kf_tcw[keep]
    centres = -np.einsum("nji,nj->ni", tcw[:, :3, :3], tcw[:, :3, 3])
    gt = np.column_stack([kf_true, np.zeros(len(kf_true))])
    r, t = rigid(centres, gt)

    kf_res = np.linalg.norm((centres @ r.T + t)[:, :2] - kf_true, axis=1)

    # frames: centres rebuilt from the planar spawn-frame poses
    tcw0 = origin(kf_time, kf_tcw)
    rel = (
        np.einsum("ij,nj->ni", tcw0[:3, :3], centres) + tcw0[:3, 3]
    )  # keyframes in the spawn camera
    height = float(np.median(rel[:, 1]))

    def centre_of(planar):
        spawn_cam = np.column_stack([-planar[:, 1], np.full(len(planar), height), planar[:, 0]])
        return (spawn_cam - tcw0[:3, 3]) @ tcw0[:3, :3]  # inverse of x -> R x + t

    spawn_kf = np.column_stack([rel[:, 2], -rel[:, 0]])
    check = np.linalg.norm(centre_of(spawn_kf) - centres, axis=1)
    print(f"{args.data}: {keep.sum()} keyframes of map {main_map} fitted, SE(3) no scale")
    print(
        f"  rebuilding centres from planar poses (keyframes): median {np.median(check):.3f} m, "
        f"max {check.max():.3f} m"
    )
    fkeep = arrays["frame_map"] == main_map
    f_time, f_pose = arrays["frame_time"][fkeep], arrays["frame_pose"][fkeep]
    f_true, f_route, f_index = true_xy(f_time)
    f_res = np.linalg.norm((centre_of(f_pose) @ r.T + t)[:, :2] - f_true, axis=1)

    glob = np.concatenate([[0], np.cumsum(lengths)])
    f_global = glob[f_route] + f_index
    k_global = glob[kf_route] + kf_index
    # distance in frames to the nearest keyframe of the same route
    near = np.full(len(f_global), np.inf)
    nearest = np.zeros(len(f_global), int)
    for rt in range(len(lengths)):
        fs, ks = np.where(f_route == rt)[0], np.where(kf_route == rt)[0]
        if len(ks) == 0:
            continue
        ki = np.sort(kf_index[ks])
        pos = np.searchsorted(ki, f_index[fs])
        lo, hi = ki[np.clip(pos - 1, 0, len(ki) - 1)], ki[np.clip(pos, 0, len(ki) - 1)]
        pick = np.where(np.abs(f_index[fs] - lo) <= np.abs(hi - f_index[fs]), lo, hi)
        near[fs] = np.abs(f_index[fs] - pick)
        order = {int(i): int(k) for i, k in zip(kf_index[ks], ks, strict=True)}
        nearest[fs] = [order[int(i)] for i in pick]

    print(
        f"\n  horizontal residual to the true position, m{'':<8}{'n':>7}"
        + "".join(f"{f'p{p}':>8}" for p in PERCENTILES)
    )
    table("keyframes", kf_res)
    table("frames, all", f_res)
    for rt in range(len(lengths)):
        table(f"frames, route {rt}", f_res[f_route == rt])
    table("frames that are keyframes", f_res[near == 0])
    table(f"frames within {NEAR_FRAMES} of a keyframe", f_res[(near > 0) & (near <= NEAR_FRAMES)])
    table(f"frames farther than {NEAR_FRAMES}", f_res[near > NEAR_FRAMES])
    for rt in range(len(lengths)):
        table(f"keyframes, route {rt}", kf_res[kf_route == rt])

    close = (near > 0) & (near <= NEAR_FRAMES)
    spawn_f = np.column_stack([f_pose[:, 0], f_pose[:, 1]])
    d_map = np.hypot(*(spawn_f[close] - spawn_kf[nearest[close]]).T)
    d_true = np.hypot(*(f_true[close] - kf_true[nearest[close]]).T)
    print(
        "\n  local consistency, no fit: | map distance - true distance | to the nearest keyframe, m"
    )
    table(f"frames within {NEAR_FRAMES} of a keyframe", np.abs(d_map - d_true))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=130)
    ax.scatter(f_global, f_res, s=2, color="#8fa8c8", label=f"frames ({len(f_res)})", linewidths=0)
    ax.scatter(
        k_global, kf_res, s=7, color="#d4561f", label=f"keyframes ({len(kf_res)})", linewidths=0
    )
    for edge in glob[1:-1]:
        ax.axvline(edge, color="#555555", lw=0.8, ls=":")
    for rt in range(len(lengths)):
        ax.text(glob[rt] + 60, ax.get_ylim()[1] * 0.97, f"route {rt}", va="top", fontsize=8)
    ax.set_xlabel("frame index in the recording (routes back to back)")
    ax.set_ylabel("horizontal residual to the true position (m)")
    ax.set_title("One SE(3) fit of the keyframes: residual of frames vs keyframes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.legend(frameon=False, markerscale=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
