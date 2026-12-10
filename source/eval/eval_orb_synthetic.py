"""
ORB-SLAM3 on synthetic sequences in a straight corridor of the simulator's maze: why the
monocular map scale decays, and what RGB-D gives instead.

    uv run source/eval/eval_orb_synthetic.py
    uv run source/eval/eval_orb_synthetic.py --sequences S1 S3 --modes mono true image

The camera is rendered at known poses (``Simulator.render``), always moving along the corridor
axis (+x): a FORWARD tick moves FORWARD_M, a turn tick rotates TURN_RAD (S4's also moves 0.01 m).
Sequences (the corridor is 4 m, so they are scaled to fit):
  S1  125 FORWARD ticks.
  S2  50 FORWARD, an in-place turn of 360 degrees (105 ticks), 50 FORWARD.
  S3  25 FORWARD, then four turns of a quarter circle, 25 FORWARD after each.
  S4  as S3 with 18 FORWARD ticks between the turns and 0.01 m moved on each turn tick.
  S5  S1 in an open area (0.8 m from the walls) instead of the corridor.
  S6  S1 with Tracking.SearchRadiusScale 3 (a wider local-map search).
Modes: ``mono`` (Sensor.MONOCULAR), ``true`` (RGB-D, the exact depth of the true grid: walls are
slabs WALL_HEIGHT_M high, the floor the plane TRUE_CAMERA_HEIGHT_M below the camera) and ``image``
(RGB-D, the depth image of build_map.py: ``orbslam_nav.depth``, from the frame alone).

Per run: the tracking states; the map scale at the start of each FORWARD phase (the estimated
translation over the last SCALE_TICKS FORWARD ticks over their true length, map units per metre;
RGB-D should give 1) and relative to the first phase; and, per map, the final keyframes against
the true poses (z = 0): the Sim(3) fit's scale and xy error, and the SE(3) ATE without a scale fit.
"""

from __future__ import annotations

import argparse
import collections
import tempfile
from pathlib import Path

import cv2
import numpy as np
from geometry import CAMERA_HEIGHT
from orbslam_nav import config
from orbslam_nav.depth import depth_image

SEED = 10
"""The maze's seed (the simulator's, and the motion noise's)."""
CORRIDOR = (0.2, 5.8)
"""x, y of the corridor's first cell centre at seed 10; it runs along +x for 4 m."""
OPEN_AREA = (1.0, 1.3)
"""A free area (1.6 m x 5.8 m) of the world below; the path runs along +x, 0.8 m from the walls."""
OPEN_WORLD = {"room_density": 0.5, "max_room_size": 10}
FORWARD_M = 0.03
TURN_RAD = 0.06
"""``sim.ANGULAR_SPEED * sim.TICK_SECONDS``: what a turn tick rotates."""
SCALE_TICKS = 10
WALL_HEIGHT_M = 0.30
TRUE_CAMERA_HEIGHT_M = 0.212
"""Fitted on renders of the simulator (``geometry.CAMERA_HEIGHT`` is 0.20)."""
DT = config.DT
SEQUENCES = ("S1", "S2", "S3", "S4", "S5", "S6")
MODES = ("mono", "true", "image")


def sequence(name: str) -> list[tuple[str, float]]:
    """(action, metres along the corridor) per tick: F forward, L turn left."""
    forward = lambda n: [("F", FORWARD_M)] * n  # noqa: E731
    turn = lambda n, move=0.0: [("L", move)] * n  # noqa: E731
    if name in ("S1", "S5", "S6"):
        return forward(125)
    if name == "S2":
        return forward(50) + turn(105) + forward(50)
    turns = [26, 26, 26, 27]  # 105 ticks = 360.9 degrees, as S2
    if name == "S3":
        seq = forward(25)
        for n in turns:
            seq += turn(n) + forward(25)
        return seq
    if name == "S4":
        seq = forward(18)
        for n in turns:
            seq += turn(n, 0.01) + forward(18)
        return seq
    raise ValueError(name)


def poses(seq: list[tuple[str, float]], origin: tuple[float, float]) -> np.ndarray:
    """True (x, y, yaw) of the first frame and after each tick."""
    x, y = origin
    yaw = 0.0
    out = [(x, y, yaw)]
    for action, move in seq:
        x += move
        yaw += TURN_RAD if action == "L" else 0.0
        out.append((x, y, yaw))
    return np.array(out)


def true_depth(world, pose) -> np.ndarray:
    """The exact z-depth image (float32, metres, 0 where nothing is seen) of the true grid from
    ``pose``: walls are vertical slabs from the floor to WALL_HEIGHT_M (a thin plane between every
    two 4-adjacent wall cells), the floor is TRUE_CAMERA_HEIGHT_M below the camera; nothing is
    seen beyond the renderer's far plane."""
    cam, (x, y, yaw) = world.camera, pose
    cells, size = world.occupancy, world.cell_size
    along_x = np.array(
        [(r * size, c * size, (c + 1) * size) for r, c in np.argwhere(cells[:, :-1] & cells[:, 1:])]
    ).reshape(-1, 3)
    along_y = np.array(
        [(c * size, r * size, (r + 1) * size) for r, c in np.argwhere(cells[:-1] & cells[1:])]
    ).reshape(-1, 3)
    a = (np.arange(cam["width"]) + 0.5 - cam["cx"]) / cam["fx"]
    ang = yaw - np.arctan(a)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_y = (along_x[:, 0][None, :] - y) / dy  # planes of constant y
        ok_y = (
            (t_y > 0)
            & (x + t_y * dx >= along_x[:, 1] - 1e-9)
            & (x + t_y * dx <= along_x[:, 2] + 1e-9)
        )
        t_x = (along_y[:, 0][None, :] - x) / dx  # planes of constant x
        ok_x = (
            (t_x > 0)
            & (y + t_x * dy >= along_y[:, 1] - 1e-9)
            & (y + t_x * dy <= along_y[:, 2] + 1e-9)
        )
    dist = np.minimum(
        np.where(ok_y, t_y, np.inf).min(axis=1), np.where(ok_x, t_x, np.inf).min(axis=1)
    )
    b = ((np.arange(cam["height"]) + 0.5 - cam["cy"]) / cam["fy"])[:, None]
    s_wall = (dist / np.sqrt(1 + a**2))[None, :]  # z-depth of the wall on the column's ray
    with np.errstate(divide="ignore", invalid="ignore"):
        s_floor = np.where(b > 0, TRUE_CAMERA_HEIGHT_M / b, np.inf)
    z_hit = TRUE_CAMERA_HEIGHT_M - b * s_wall  # height of the wall point on the pixel's ray
    floor = (b > 0) & (s_floor < s_wall)
    wall = ~floor & (z_hit >= 0) & (z_hit <= WALL_HEIGHT_M) & np.isfinite(s_wall)
    depth = np.where(floor, s_floor, np.where(wall, s_wall, 0.0))
    depth[depth > cam["far"]] = 0.0
    return depth.astype(np.float32)


def camera_centres(tcw: list) -> np.ndarray:
    return np.array([-p[:3, :3].T @ p[:3, 3] for p in tcw])


def umeyama(est: np.ndarray, truth: np.ndarray, with_scale: bool = True):
    """``s, R, t`` with truth ~ s R est + t (a proper rotation; s = 1 without ``with_scale``)."""
    mu_e, mu_t = est.mean(0), truth.mean(0)
    u, d, vt = np.linalg.svd((truth - mu_t).T @ (est - mu_e) / len(est))
    sign = np.diag([1, 1, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    r = u @ sign @ vt
    s = (d * np.diag(sign)).sum() / ((est - mu_e) ** 2).sum(1).mean() if with_scale else 1.0
    return s, r, mu_t - s * r @ mu_e


def scales(tcw: list, actions: list[str]) -> np.ndarray:
    """Per frame: the estimated translation over the last SCALE_TICKS ticks over their true
    length; NaN where those ticks are not all FORWARD or either end has no pose."""
    out = np.full(len(tcw), np.nan)
    n = SCALE_TICKS
    for i in range(n, len(tcw)):
        if (
            all(a == "F" for a in actions[i - n : i])
            and tcw[i] is not None
            and tcw[i - n] is not None
        ):
            a, b = camera_centres([tcw[i - n], tcw[i]])
            out[i] = np.linalg.norm(b - a) / (n * FORWARD_M)
    return out


def forward_phases(actions: list[str]) -> list[tuple[int, int]]:
    """The first and last frame of each run of FORWARD ticks."""
    phases, start = [], None
    for i, a in enumerate([*actions, "L"]):
        if a == "F" and start is None:
            start = i
        elif a != "F" and start is not None:
            phases.append((start + 1, i))
            start = None
    return phases


def run(name: str, mode: str) -> dict:
    """One sequence in one mode: the poses ORB-SLAM3 gave, its states and its final keyframes."""
    import orbslam3_py
    import vis_nav_sim as sim

    open_area = name == "S5"
    world = sim.Simulator(
        sim.Textures.find(),
        SEED,
        motion_noise=sim.DEFAULT_NOISE,
        motion_seed=SEED,
        **(OPEN_WORLD if open_area else {}),
    )
    seq = sequence(name)
    truth = poses(seq, OPEN_AREA if open_area else CORRIDOR)
    flags = {"Tracking.SearchRadiusScale": 3} if name == "S6" else {}
    sensor = orbslam3_py.Sensor.MONOCULAR if mode == "mono" else orbslam3_py.Sensor.RGBD
    with tempfile.TemporaryDirectory() as tmp:
        settings = config.write(Path(tmp) / "slam.yaml", flags)
        with config.captured_log(Path(tmp) / "log.txt"):
            slam = orbslam3_py.System(str(config.VOCAB), str(settings), "", sensor)
            states, tcw, clock = [], [], 0.0
            for pose in truth:
                config.wait_idle(slam)
                jpeg = world.jpeg(world.render(*pose))
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if mode == "mono":
                    estimate = slam.track_monocular(frame, clock)
                else:
                    depth = (
                        true_depth(world, pose)
                        if mode == "true"
                        else depth_image(frame, CAMERA_HEIGHT)
                    )
                    estimate = slam.track_rgbd(frame, depth, clock)
                clock += DT
                states.append(slam.tracking_state())
                tcw.append(None if estimate is None else np.array(estimate, float))
            config.wait_idle(slam)
            keyframes, maps = slam.get_all_keyframes(), slam.list_maps()
            config.shutdown(slam)
    return {
        "states": states,
        "tcw": tcw,
        "keyframes": keyframes,
        "maps": maps,
        "truth": truth,
        "actions": [a for a, _ in seq],
    }


def report(name: str, mode: str, r: dict) -> None:
    states, actions, truth = r["states"], r["actions"], r["truth"]
    print(f"\n== {name} {mode}: {len(actions)} ticks, states {dict(collections.Counter(states))}")
    print(f"maps at the end (id, keyframes, points): {r['maps']}")
    scale = scales(r["tcw"], actions)
    first = None
    print("map scale at the start of each FORWARD phase (map units per metre):")
    print(f"  {'phase':>5} {'frames':>9} {'scale':>8} {'relative':>9} {'min / max':>14}")
    for k, (a, b) in enumerate(forward_phases(actions)):
        valid = [i for i in range(a, b + 1) if np.isfinite(scale[i])]
        if not valid:
            print(f"  {k:>5} {f'{a}-{b}':>9} {'-':>8}")
            continue
        value = scale[valid[0]]
        first = value if first is None else first
        low, high = np.nanmin(scale[valid]), np.nanmax(scale[valid])
        span = f"{low:.3g} / {high:.3g}"
        print(f"  {k:>5} {f'{a}-{b}':>9} {value:>8.3g} {value / first:>9.3g} {span:>14}")
    ids, stamps, tcw = r["keyframes"]
    frames = np.rint(stamps / DT).astype(int)
    print("final keyframes against the true poses (z = 0):")
    ate = "SE3 ATE rmse / median / max m"
    print(f"  {'map':>4} {'keyframes':>9} {'Sim3 scale':>10} {'rmse xy m':>10} {ate:>32}")
    for m in sorted(set(ids.tolist())):
        sel = np.where(ids == m)[0]
        if len(sel) < 4:
            print(f"  {m:>4} {len(sel):>9}")
            continue
        est = camera_centres(list(tcw[sel]))
        gt = np.c_[truth[frames[sel], :2], np.zeros(len(sel))]
        s, rot, t = umeyama(est, gt)
        rmse_xy = np.sqrt(((gt - (s * est @ rot.T + t))[:, :2] ** 2).sum(1).mean())
        _, rot1, t1 = umeyama(est, gt, with_scale=False)
        err = np.linalg.norm(gt - (est @ rot1.T + t1), axis=1)
        print(
            f"  {m:>4} {len(sel):>9} {s:>10.3f} {rmse_xy:>10.3f} "
            f"{f'{np.sqrt((err**2).mean()):.3f} / {np.median(err):.3f} / {err.max():.3f}':>32}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=list(SEQUENCES))
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = p.parse_args()
    for name in args.sequences:
        for mode in args.modes:
            report(name, mode, run(name, mode))


if __name__ == "__main__":
    main()
