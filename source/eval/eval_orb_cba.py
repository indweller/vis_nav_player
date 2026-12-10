"""
Before and after of orbslam_nav/constrained_ba.py: accuracy, heading score, cost per edge type.

    uv run source/eval/eval_orb_cba.py --data data/eval/dev_like/10-c1 --pairs "" _cba
    uv run source/eval/eval_orb_cba.py --data data/8869523a7415 --pairs _c1 _c1_cba _c2 _c2_cba

``--pairs`` are atlas suffixes, in (before, after) pairs. Per pair, each atlas's spawn map:
  - accuracy: with poses.json in the recording, the keyframes' ATE (SE(3), no scale, true z = 0, as
    eval_orb_map.py); otherwise the residual to the map agent's poses (eval_orb_frame_fit.py, a
    floor similarity). Median / p90 / max, metres;
  - heading score (eval_orb_heading.py): n:median/p90 degrees over the keyframes in a FORWARD run;
  - the after atlas's ``orb_cba<suffix>.json``: per edge type, before -> after, of the cost under
    robust kernels (what the BA minimises) and of the raw sum of squared whitened errors, with the
    edge count, then the median edge and the reprojection edges that were behind their camera.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from eval_orb_frame_fit import fit
from eval_orb_heading import score
from eval_orb_map import rigid, truth_of
from orbslam_nav.build_map import frame_of, map_path

TYPES = ("reprojection", "planarity", "heading", "odometry")


def error(data: Path) -> tuple[str, np.ndarray]:
    """The label and the per-keyframe error (m) of the spawn map of ``$ORB_CACHE_SUFFIX``."""
    if not (data / "traj_0" / "poses.json").exists():
        return "fit", fit(data).residual
    with np.load(map_path(data)) as saved:
        kf_map, kf_time, kf_tcw, lengths = (
            saved[k] for k in ("kf_map", "kf_time", "kf_tcw", "lengths")
        )
    truth = truth_of(data)
    route, frame = frame_of(kf_time, lengths)
    keep = np.where(kf_map == kf_map[int(np.argmin(kf_time))])[0]
    world = np.array([truth[r][f] for r, f in zip(route[keep], frame[keep], strict=True)])
    centres = -np.einsum("nji,nj->ni", kf_tcw[keep, :3, :3], kf_tcw[keep, :3, 3])
    gt = np.column_stack([world[:, :2], np.zeros(len(keep))])
    r, t = rigid(centres, gt)
    return "ATE", np.linalg.norm(gt - (centres @ r.T + t), axis=1)


def costs(data: Path, suffix: str) -> list[str]:
    report = json.loads((data / f"orb_cba{suffix}.json").read_text())
    lines = [
        f"  priors {report['priors']}, sigmas {report['sigmas']}, {report['iterations']} iterations"
    ]
    for name in TYPES:
        b, a = report["before"][name], report["after"][name]
        if b["count"]:
            lines.append(
                f"  {name:<13}{b['count']:>8} edges  robust {b['robust']:>12.5g} -> "
                f"{a['robust']:>12.5g}  chi2 {b['chi2']:>12.5g} -> {a['chi2']:>12.5g}  "
                f"median {b['median']:>8.2f} -> {a['median']:.2f}"
            )
    behind = report["before"]["reprojection"]["behind"], report["after"]["reprojection"]["behind"]
    lines.append(f"  reprojection edges behind their camera: {behind[0]} -> {behind[1]}")
    lines.append(
        f"  vertical axis {np.round(report['down'], 4).tolist()}, height {report['height']:.4f} m, "
        f"axis offset {math.degrees(report['heading_offset']):.2f} deg"
    )
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pairs", nargs="+", required=True, help="before and after suffixes, in pairs")
    args = p.parse_args()
    if len(args.pairs) % 2:
        raise SystemExit("--pairs: an even number of suffixes")
    for before, after in zip(args.pairs[::2], args.pairs[1::2], strict=True):
        print(f"{args.data}: {before or '(plain)'} -> {after}")
        for suffix in (before, after):
            os.environ["ORB_CACHE_SUFFIX"] = suffix
            label, e = error(args.data)
            print(
                f"  {suffix or '(plain)':<20}{label} median {np.median(e):.3f}  "
                f"p90 {np.percentile(e, 90):.3f}"
                f"  max {e.max():.3f} m   heading {score(args.data)}"
            )
        print("\n".join(costs(args.data, after)))


if __name__ == "__main__":
    main()
