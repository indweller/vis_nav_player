"""Isolated local-only Variant C evaluator, preserving the stock navigation decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import eval_dev_like as evaluation
import geometry
import localiser
import mapping
import numpy as np
import vis_nav_sdk.updates as sdk_updates
import vis_nav_sim as sim
from eval_map import Frame
from vis_nav_sdk import Action

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "recordings"
OUTPUT = ROOT / "episodes"
TRACE = ROOT / "traces"
META = ROOT / "metadata"
for directory in (DATA, OUTPUT, TRACE, META):
    directory.mkdir(parents=True, exist_ok=True)


def no_network(*args, **kwargs):
    raise RuntimeError("Network access disabled for local evaluation")


socket.create_connection = no_network
socket.socket.connect = no_network
urllib.request.urlopen = no_network
sdk_updates.latest = lambda *args, **kwargs: None
textures = sim.Textures.find(download=False)
evaluation.textures = lambda: textures
evaluation.DATA_ROOT, evaluation.OUT_ROOT = DATA, OUTPUT
_original_explore = evaluation.explore


def protected_explore(seed, world):
    folder = DATA / f"{seed}-m41"
    if not folder.is_dir() or not (folder / "traj_0/poses.json").is_file():
        raise RuntimeError(f"Verified local recording is missing; refusing to regenerate: {folder}")
    if folder.exists():
        manifest = META / f"recording_{seed}.json"
        if not manifest.exists():
            raise RuntimeError(f"Refusing to replace or reuse unverified recording: {folder}")
        saved = json.loads(manifest.read_text())
        for rel, digest in saved["sha256"].items():
            if sha(folder / rel) != digest:
                raise RuntimeError(f"Recording differs from verified provenance: {rel}")
        map_record = META / f"frozen_map_{seed}.json"
        if not map_record.exists():
            raise RuntimeError("Refusing to reuse recording without a completed frozen map")
        info = json.loads(map_record.read_text())
        if sha(folder / "map_graph.npz") != info["sha256"]:
            raise RuntimeError("Frozen map hash does not match the recorded provenance")
        expected = {
            "rows": 41,
            "cols": 41,
            "msaa": 4,
            "routes": 3,
            "capture_every": 3,
            "seed": seed,
            "noise": list(sim.DEFAULT_NOISE),
        }
        if json.loads((folder / "dev_like.json").read_text())["settings"] != expected:
            raise RuntimeError("Refusing to replace recording with incompatible settings")
    result = _original_explore(seed, world)
    if not (META / f"recording_{seed}.json").exists():
        files = [p for p in folder.rglob("*") if p.is_file()]
        inventory = {str(p.relative_to(folder)): sha(p) for p in sorted(files)}
        (META / f"recording_{seed}.json").write_text(
            json.dumps({"sha256": inventory}, indent=2) + "\n"
        )
    return result


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


evaluation.explore = protected_explore
_choose_goals = evaluation.choose_goals


def save_goal_photos(*args, **kwargs):
    goals = _choose_goals(*args, **kwargs)
    directory = (
        META / f"goals_{os.environ['GENERALIZATION_SEED']}_{os.environ['GENERALIZATION_TAG']}"
    )
    directory.mkdir(exist_ok=False)
    records = []
    for goal in goals:
        hashes = []
        for index, photo in enumerate(goal.photos):
            path = directory / f"goal{goal.id}_{index}.png"
            ok, encoded = cv2.imencode(".png", photo)
            if not ok:
                raise RuntimeError("Cannot encode goal photo")
            path.write_bytes(encoded.tobytes())
            hashes.append(sha(path))
        records.append({"id": goal.id, "pose": goal.pose, "photos_sha256": hashes})
    (directory / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    return goals


evaluation.choose_goals = save_goal_photos
_score_run = evaluation.score_run


def score_with_unscored(agent, goal, repeat, result, session, args):
    row, ticks = _score_run(agent, goal, repeat, result, session, args)
    if result is None:
        for key in (
            "points_distance",
            "points_heading",
            "points_spl",
            "points",
            "spl",
            "sdk_points",
            "sdk_spl",
        ):
            row[key] = math.nan
        row["outcome"] = (
            "unscored_abort"
            if agent.checkin_reason == "unresolved_stall"
            else "censored_or_timeout"
        )
        row["sdk_agrees"] = 0
    return row, ticks


evaluation.score_run = score_with_unscored
# Observe the original mapper inputs after the original grid construction has completed.
_original_grid = mapping.make_grid


def inspected_grid(tracked, poses):
    grid = _original_grid(tracked, poses)
    low = np.asarray(grid.origin)
    high = low + np.asarray(grid.log_odds.shape[::-1]) * grid.res
    points = clipped = frames = frame_out = 0
    for route, node_poses in zip(tracked, poses, strict=True):
        all_poses = mapping.corrected_frame_poses(route.poses, node_poses)
        frames += len(all_poses)
        frame_out += int(
            np.sum(((all_poses[:, :2] < low) | (all_poses[:, :2] >= high)).any(axis=1))
        )
        for node, pose in zip(route.nodes, node_poses, strict=True):
            local = node.local[np.isfinite(node.local).all(axis=1)]
            if len(local):
                xy = geometry.transform(tuple(pose), local)
                points += len(xy)
                clipped += int(np.sum(((xy < low) | (xy >= high)).any(axis=1)))
    info = {
        "shape": list(grid.log_odds.shape),
        "origin": low.tolist(),
        "upper_exclusive": high.tolist(),
        "resolution": grid.res,
        "geometry_extent": grid.geometry_extent,
        "mapper_wall_samples": points,
        "wall_samples_outside": clipped,
        "frame_poses": frames,
        "frame_poses_outside": frame_out,
    }
    name = META / f"grid_{os.environ['GENERALIZATION_SEED']}.json"
    if name.exists():
        raise RuntimeError(f"Refusing to overwrite grid inspection: {name}")
    name.write_text(json.dumps(info, indent=2) + "\n")
    print("grid inspection:", json.dumps(info), flush=True)
    return grid


mapping.make_grid = inspected_grid
current = {}
in_vo = False
_original_match = geometry.match_features
_original_relative = geometry.relative_pose
_original_manhattan = localiser.manhattan_yaw
_original_fix = localiser.Localiser._fix


def observed_match(a, b, *args, **kwargs):
    result = _original_match(a, b, *args, **kwargs)
    if in_vo:
        current["matches"] = len(result)
        current["previous_features"] = 0 if a.des is None else len(a.des)
        current["current_features"] = 0 if b.des is None else len(b.des)
    return result


def observed_relative(a, b, matches, rng, **kwargs):
    if in_vo:
        pa, pb = a.wall[matches[:, 0]], b.wall[matches[:, 1]]
        with np.errstate(invalid="ignore"):
            current["usable_wall_matches"] = int(
                np.sum(
                    (np.hypot(*pa.T) <= geometry.FIT_RANGE)
                    & (np.hypot(*pb.T) <= geometry.FIT_RANGE)
                )
            )
    fit = _original_relative(a, b, matches, rng, **kwargs)
    if in_vo:
        current["rigid_inliers"] = None if fit is None else int(fit[1])
    return fit


def observed_vo(previous, view, rng):
    global in_vo
    in_vo = True
    try:
        result = evaluation._visual_odometry(previous, view, rng)
    finally:
        in_vo = False
    evaluation.VO["called"] = True
    evaluation.VO["fallback"] = result is None or not mapping.plausible(result)
    current["vo_step"] = result
    return result


def observed_manhattan(points):
    result = _original_manhattan(points)
    current["manhattan_deg"], current["manhattan_confidence"] = result
    return result


def observed_fix(self, view):
    current["fix_executed"] = True
    result = _original_fix(self, view)
    current["fix_result"] = result
    return result


geometry.match_features = observed_match
geometry.relative_pose = observed_relative
localiser.manhattan_yaw = observed_manhattan
localiser.Localiser._fix = observed_fix
evaluation.counted_visual_odometry = observed_vo
BaseAgent = evaluation.DevAgent
_original_drive = evaluation.drive
BaseTruth = evaluation.Truth


class AnchoredTruth(BaseTruth):
    """Align the actual optimized first map pose with its recorded simulator truth."""

    def __init__(self, world, agent, truth):
        super().__init__(world, agent, truth)
        mapped = tuple(agent.store.poses[0][0])
        actual = tuple(truth[0][0])
        self.frame = Frame(mapped, actual)
        mapped_check = self.frame.to_map(np.array([actual]))[0]
        world_check = self.frame.pose_to_world(mapped)
        if not np.allclose(mapped_check, mapped, atol=1e-9) or not np.allclose(
            world_check, actual, atol=1e-9
        ):
            raise RuntimeError("Ground-truth rigid frame failed the optimized-anchor check")
        output = META / (
            f"transform_{os.environ['GENERALIZATION_SEED']}_{os.environ['GENERALIZATION_TAG']}.json"
        )
        if output.exists():
            raise RuntimeError(f"Refusing to overwrite transform record: {output}")
        output.write_text(
            json.dumps(
                {
                    "first_map_pose": mapped,
                    "first_world_pose": actual,
                    "world_spawn": world.spawn,
                    "first_world_to_map_check": mapped_check.tolist(),
                    "first_map_to_world_check": world_check,
                    "note": "Single optimized-frame anchor; other map distortion "
                    "remains measurable.",
                },
                indent=2,
            )
            + "\n"
        )


evaluation.Truth = AnchoredTruth


class StalledEpisode(Exception):
    """The external evaluator censored a stationary episode, without issuing an action."""


def drive_with_censor(agent, factory, goal, repeat, args):
    try:
        return _original_drive(agent, factory, goal, repeat, args)
    except StalledEpisode:
        agent.checkin_reason = "censored_stall"
        print(f"CENSORED goal {goal.id}: {agent.consecutive_blocked} stationary steps", flush=True)
        return None, factory.session


evaluation.drive = drive_with_censor


class RecordingAgent(BaseAgent):
    def setup(self, info):
        super().setup(info)
        self.previous_image = None
        self.saved_pairs = 0
        self.trace_stream = None
        self.evaluation_index = 0
        self.consecutive_blocked = 0

    def act(self, obs):
        current.clear()
        before = tuple(self.localiser.pose)
        current["fix_due"] = (
            self.localiser.focus is not None
            or (self.localiser.ticks + 1) % self.localiser.fix_every == 0
        )
        decision = super().act(obs)
        tick = self.log[-1]
        if decision[0] & Action.QUIT:
            tick["action"] = "QUIT"
        self.consecutive_blocked = self.consecutive_blocked + 1 if tick["blocked"] else 0
        if self.trace_stream is None:
            name = TRACE / (
                f"seed{os.environ['GENERALIZATION_SEED']}_goal{self.goal_info.id}_"
                f"{os.environ['GENERALIZATION_TAG']}.jsonl"
            )
            self.trace_stream = name.open("x")
        step = current.get("vo_step")
        predicted = None
        if step is not None and not evaluation.VO["fallback"]:
            predicted = geometry.compose(before, step)
            confidence = current.get("manhattan_confidence")
            if confidence is not None and confidence >= geometry.MANHATTAN_CONFIDENCE:
                predicted = (*predicted[:2], geometry.snap(predicted[2], current["manhattan_deg"]))
        true_step = tick["applied"]
        estimated_delta = geometry.between(before, tick["estimate"])
        centre_range = self._centre_range()
        row = {
            "tick": tick["tick"],
            "previous_action": tick["taken"],
            "action": tick["action"],
            "truth_pose": tick["true"],
            "estimate_pose": tick["estimate"],
            "true_step": true_step,
            "estimated_step": estimated_delta,
            "predicted_after_manhattan": predicted,
            "fix_status": tick["status"],
            "lost": tick["lost"],
            "fix_due": current.get("fix_due"),
            "fix_executed": current.get("fix_executed", False),
            "fix_result": current.get("fix_result"),
            "vo_source": tick["vo_source"],
            "vo_fallback": tick["vo_fallback"],
            "sigma": tick["sigma"],
            "blocked_proxy": tick["blocked"],
            "guard": tick["guard"],
            "centre_range_m": centre_range if math.isfinite(centre_range) else None,
            "replan": self.update.replan,
            "mode": tick["mode"],
            "homing_decisions": self.homing_steps,
            "act_ms": self.act_s[-1] * 1000,
            "geodesic_m": tick["geodesic"],
            "grey_diff": tick["grey_diff"],
            "recovery_events": getattr(self, "recovery_events", []),
            "confirmation_support": getattr(self.localiser, "fix_support", None),
            "consecutive_blocked_proxy": self.consecutive_blocked,
            "censored_before_action": self.consecutive_blocked >= args.stall_limit,
            **{
                k: v
                for k, v in current.items()
                if k not in ("fix_due", "fix_executed", "fix_result")
            },
        }
        if (
            tick["taken"] == "FORWARD"
            and true_step is not None
            and self.previous_image is not None
            and abs(math.degrees(estimated_delta[2])) >= 8
            and self.saved_pairs < 30
        ):
            folder = TRACE / (
                f"seed{os.environ['GENERALIZATION_SEED']}_goal{self.goal_info.id}_"
                f"{os.environ['GENERALIZATION_TAG']}_pairs"
            )
            folder.mkdir(exist_ok=True)
            for label, image in [("previous", self.previous_image), ("current", obs.image)]:
                (folder / f"{tick['tick']:05d}_{label}.jpg").write_bytes(self.encode(image))
            row["pair_directory"] = str(folder.relative_to(ROOT))
            self.saved_pairs += 1
        self.previous_image = obs.image.copy()
        if row["censored_before_action"]:
            image = TRACE / (
                f"seed{os.environ['GENERALIZATION_SEED']}_goal{self.goal_info.id}_"
                f"{os.environ['GENERALIZATION_TAG']}_censored.jpg"
            )
            image.write_bytes(self.encode(obs.image))
            row["censored_image"] = str(image.relative_to(ROOT))
        self.trace_stream.write(json.dumps(row, allow_nan=True) + "\n")
        self.trace_stream.flush()
        self.evaluation_index += 1
        if self.consecutive_blocked >= args.stall_limit:
            raise StalledEpisode
        return decision

    def finish(self, result):
        try:
            return super().finish(result)
        finally:
            if self.trace_stream is not None:
                self.trace_stream.close()


evaluation.DevAgent = RecordingAgent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, required=True, choices=(101, 102, 103))
parser.add_argument("--only", default="0")
parser.add_argument("--tag", required=True)
parser.add_argument("--stall-limit", type=int, default=1000)
args = parser.parse_args()
if args.stall_limit <= 0:
    raise SystemExit("stall-limit must be positive")
if not args.tag.replace("_", "").replace("-", "").isalnum():
    raise SystemExit("Invalid tag")
run_out = OUTPUT / f"{args.seed}-{args.tag}"
if run_out.exists():
    raise SystemExit(f"Refusing to overwrite output {run_out}")
os.environ["GENERALIZATION_SEED"] = str(args.seed)
os.environ["GENERALIZATION_TAG"] = args.tag
sys.argv = [
    "run_local.py",
    "--seed",
    str(args.seed),
    "--maze-size",
    "41",
    "--routes",
    "3",
    "--capture-every",
    "3",
    "--goals",
    "4",
    "--repeats",
    "1",
    "--only",
    args.only,
    "--max-steps",
    "10000",
    "--tag",
    args.tag,
]
started = time.monotonic()
try:
    evaluation.main()
finally:
    map_file = DATA / f"{args.seed}-m41" / "map_graph.npz"
    manifest = META / f"frozen_map_{args.seed}.json"
    if map_file.exists() and not manifest.exists():
        floor = geometry.FloorMask.load(map_path := Path("data/floor_mask.npz"))
        import frozen_map

        with np.load(map_file) as z:
            frozen_map.validate_grid_cache(z, floor)
        manifest.write_text(
            json.dumps(
                {
                    "sha256": sha(map_file),
                    "bytes": map_file.stat().st_size,
                    "floor_path": str(map_path),
                },
                indent=2,
            )
            + "\n"
        )
    print("wall_seconds", round(time.monotonic() - started, 3), flush=True)
