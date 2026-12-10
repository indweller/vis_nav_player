"""Compare solvers on identical recorded graph inputs; no reconstruction or network."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
import mapping  # noqa: E402


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def residuals(p, edges, measured):
    a, b = p[edges[:, 0]], p[edges[:, 1]]
    d = b[:, :2] - a[:, :2]
    c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
    xy = np.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), axis=1)
    return np.linalg.norm(xy - measured[:, :2], axis=1), np.abs(
        np.rad2deg(mapping.wrap(b[:, 2] - a[:, 2] - measured[:, 2]))
    )


def stats(p, edges, measured, loops):
    m, deg = residuals(p, edges, measured)

    def summary(x):
        return (
            {
                "rms": float(np.sqrt(np.mean(x * x))),
                "p95": float(np.percentile(x, 95)),
                "max": float(np.max(x)),
            }
            if len(x)
            else None
        )

    return {
        "translation_m": summary(m),
        "rotation_deg": summary(deg),
        "loop_translation_m": summary(m[loops]),
        "loop_rotation_deg": summary(deg[loops]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument(
        "--nodes", type=int, help="Use an induced prefix subgraph; default is full graph"
    )
    p.add_argument(
        "--output", type=Path, required=True, help="New JSON output under this worktree results"
    )
    args = p.parse_args()
    output = args.output.resolve()
    if (ROOT / "results").resolve() not in output.parents or output.exists():
        p.error("Output must be a new file below this worktree results/")
    with np.load(args.graph, allow_pickle=False) as z:
        orig = {
            k: z[k] for k in ("initial", "edges", "measured", "sigma", "anchors", "anchor_poses")
        }
    total = len(orig["initial"])
    all_edges = orig["edges"]
    if (
        orig["initial"].shape != (total, 3)
        or all_edges.ndim != 2
        or all_edges.shape[1] != 2
        or orig["measured"].shape != (len(all_edges), 3)
        or orig["sigma"].shape != (len(all_edges), 2)
        or orig["anchor_poses"].shape != (len(orig["anchors"]), 3)
        or np.any(all_edges < 0)
        or np.any(all_edges >= total)
        or np.any(orig["anchors"] < 0)
        or np.any(orig["anchors"] >= total)
    ):
        raise ValueError("Invalid recorded graph dimensions or node indices")
    n = args.nodes if args.nodes is not None else total
    if not 2 <= n <= total:
        p.error("Invalid node count")
    e = orig["edges"]
    keep = (e[:, 0] < n) & (e[:, 1] < n)
    external = (e[:, 0] >= n) & (e[:, 1] >= n)
    initial, edges, measured, sigma = (
        orig["initial"][:n].copy(),
        e[keep].copy(),
        orig["measured"][keep].copy(),
        orig["sigma"][keep].copy(),
    )
    a = orig["anchors"] < n
    anchors, anchor_poses = orig["anchors"][a].copy(), orig["anchor_poses"][a].copy()
    if not len(anchors) or not (
        np.isfinite(initial).all()
        and np.isfinite(measured).all()
        and np.isfinite(sigma).all()
        and (sigma > 0).all()
    ):
        raise ValueError("Invalid graph or no original anchor")
    # Baseline graph construction places all route odometry edges before closures.
    odom = total - len(orig["anchors"])
    loop = np.flatnonzero(keep) >= odom
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    adj = coo_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    )
    components, labels = connected_components(adj, directed=False)
    if any(not np.any(labels[anchors] == component) for component in range(components)):
        raise ValueError("Subset contains an unanchored graph component")
    report = {
        "graph": str(args.graph.resolve()),
        "sha256": digest(args.graph),
        "nodes": n,
        "original_nodes": total,
        "edges": len(edges),
        "loops": int(loop.sum()),
        "retained_loop_indices": np.flatnonzero(keep)[loop].tolist(),
        "cross_boundary_edges": int((~keep & ~external).sum()),
        "cross_boundary_loop_edges": int(((~keep & ~external) & (np.arange(len(e)) >= odom)).sum()),
        "external_edges": int(external.sum()),
        "external_loop_edges": int((external & (np.arange(len(e)) >= odom)).sum()),
        "anchors": anchors.tolist(),
        "components": int(components),
        "initial_residuals": stats(initial, edges, measured, loop),
        "solvers": {},
    }
    solutions = {}
    for name in ("scipy", "gtsam"):
        print(f"Starting {name}: {n} nodes, {len(edges)} edges, {loop.sum()} loops", flush=True)
        start = time.perf_counter()
        args = (
            initial.copy(),
            edges.copy(),
            measured.copy(),
            sigma.copy(),
            anchors.copy(),
            anchor_poses.copy(),
        )
        diagnostics = {}
        if name == "scipy":
            original = mapping.least_squares

            def capture(*a, _original=original, _diagnostics=diagnostics, **kw):
                solved = _original(*a, **kw)
                _diagnostics.update(
                    status=int(solved.status),
                    message=str(solved.message),
                    nfev=int(solved.nfev),
                    cost=float(solved.cost),
                )
                return solved

            with patch.object(mapping, "least_squares", capture):
                result = mapping.SOLVERS[name](*args)
        else:
            result = mapping.SOLVERS[name](*args, diagnostics=diagnostics)
        solutions[name] = result
        report["solvers"][name] = {
            "seconds": time.perf_counter() - start,
            "residuals": stats(result, edges, measured, loop),
            "finite": bool(np.isfinite(result).all()),
            "optimizer": diagnostics,
        }
    diff = solutions["gtsam"] - solutions["scipy"]
    report["solution_disagreement"] = {
        "translation_rms_m": float(np.sqrt(np.mean(np.sum(diff[:, :2] ** 2, axis=1)))),
        "translation_max_m": float(np.max(np.linalg.norm(diff[:, :2], axis=1))),
        "yaw_rms_deg": float(np.sqrt(np.mean(np.rad2deg(mapping.wrap(diff[:, 2])) ** 2))),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
