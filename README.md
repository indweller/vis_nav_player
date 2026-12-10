# Visual navigation: an ORB-SLAM3 map for the map agent

An offline ORB-SLAM3 atlas and a camera-only controller navigate a robot from a starting pose to the pose shown in four target photographs. The atlas is built with ORB-SLAM3 in RGB-D mode from the exploration pictures (the depth is read off each frame, since the recordings have none). The agent is `map_agent.MapAgent`'s navigation (planner, navigator, controller, homing, wall guard) with ORB-SLAM3 in place of the frozen SIFT map: ORB-SLAM3 localises every frame on the atlas, the planner runs over the atlas's keyframes, and the goal is placed on the atlas by the target photos.

The exploration data has no ground-truth trajectories. Poses, paths and maps are estimates; the map agent's poses (`map_graph.npz`) are the reference the evaluations use. The map agent itself (`source/map_agent.py`, described in its module docstring) is the frozen-SIFT-map agent this one builds on, and `source/colmap_nav/` on the `colmap` branch is the COLMAP alternative.

## Parts and source map

1. **ORB-SLAM3 and its bindings** — `third_party/orbslam3_py/`: ORB-SLAM3 v1.0 (commit `0df83dd`) with opt-in patches and pybind11 bindings (monocular and RGB-D; no viewer). Its README lists the settings and the Python API.
2. **Depth and frames** — `source/orbslam_nav/depth.py`, `source/orbslam_nav/frames.py`, `source/orbslam_nav/config.py`: the depth image of a frame from the floor mask and the wall ranges of `geometry.ranges`; the planar spawn-frame pose of a camera pose (x = z, y = −x, yaw from the optical axis); the RGB-D settings file and the `System` it opens.
3. **Atlas** — `source/orbslam_nav/build_map.py`: maps the routes of `data/<id>/traj_*` in order (`change_dataset()` between routes), runs a global bundle adjustment, and writes `orb_atlas<suffix>.osa` and `orb_map<suffix>.npz` (keyframes, map points, the pose of every tracked frame, the route lengths). Only the map of the earliest keyframe (the spawn map) shares the spawn frame. Options: `--serial`, `--offline-loops` (`source/orbslam_nav/revisits.py`), and `source/orbslam_nav/constrained_ba.py` (a post-pass with height, pitch, roll and heading priors).
4. **Localisation** — `source/orbslam_nav/localiser.py`: the atlas loaded in ORB-SLAM3's localisation mode (or, with `nav_mapping`, in mapping mode); a frame's pose, or the last pose advanced by the action's nominal motion when it is not localised.
5. **Goal** — `source/orbslam_nav/goal.py`: the four target photos (the goal seen at yaw + 0, 90, 180 and 270°) each give a pose by VLAD retrieval of the exploration frames, SIFT reranking and PnP against the frame's depth; the views that agree vote for the goal (`vote`), else the photos are relocalised on the atlas (`reloc`), else the view with the most inliers.
6. **Planning** — `source/orbslam_nav/planner.py`, `orb_map_agent.OrbStore`: `planner.PlaceGraph` over the spawn map's keyframes, with the map points' occupancy grid.
7. **Agent** — `source/orbslam_nav/orb_map_agent.py`: `OrbMapAgent`, with the default localiser (`MapLocaliser`) or the hybrid one, and the run log. `source/orbslam_nav/agent.py` is the earlier keyframe-graph agent.
8. **Diagnostics** — `source/eval/eval_orb_*.py`.

## Results

Hosted runs of `source/orbslam_nav/orb_map_agent.py` (the SDK's scores; each build is `data/<id>/orb_atlas<suffix>.osa`):

| Hosted run | Build | Score | SPL | Steps | Distance / heading error | Notes |
|---|---|---:|---:|---:|---|---|
| Practice 41×41 (`fa948e96c322`) | `_a2` | 10/10 | 1.00 | 787 | 0.04 m / 1° | |
| Practice 41×41 | `_a3` | 0/10 | — | 2,878 | — | |
| Practice 41×41 | `_a1` | 0/10 | — | 1,761 | — | |
| Practice 41×41 | `_s1` (`--serial`) | 0/10 | — | 1,161 | — | |
| Final (`8869523a7415`, attempt 3 of 3, session `c6775ee458d0`) | `_c1` | 0/10 | — | 1,465 | — | a wrong relocalisation at tick 51: the estimate jumped 1.8 m, leaving it 1.7 m from the map agent's localiser |

The runs are single trials. Builds of the same recording differ from run to run (ORB-SLAM3's mapping thread is not deterministic): on `fa948e96c322` the frame poses of `_a1` and `_a3` differ from `_a2`'s by a median of 1.1 and 1.2 m after a floor-plane similarity fit, and two builds with the same options (`_s1` and a rebuild) had 35 and 46 loop closures and merges.

Offline checks against the map agent's poses (`source/eval/eval_orb_path_check.py`, local rigid fit on the keyframes near the planned path; pass if the path's 90th-percentile residual is under 0.2 m and the goal differs by less than 0.15 m): none of the builds `_c1`, `_c2`, `_c6` and `_e1` of `8869523a7415` passes. `source/eval/eval_orb_events.py` classifies each loop closure and merge as real or false by the two keyframes' distance and yaw in the map agent's poses: 13 of 35 events of `_s1` are false (over 0.3 m or 20°), 21 of 46 of its rebuild, and 14 of 29 of `_e1`, with no inlier count or neighbour count that separates them cleanly. On synthetic corridor sequences (`source/eval/eval_orb_synthetic.py`) the monocular map scale decays (in the in-place-turn sequence S2 it is 0.22 map units per metre in the second straight stretch against 1.6 in the first), while RGB-D keeps it near 1 with the true depth (keyframe ATE 0.012–0.022 m) and with the image depth (0.021–0.034 m); in an open area (S5) RGB-D also degrades.

**Why the runs fail.** The agent takes ORB-SLAM3's pose on the atlas as it comes, so one wrong relocalisation or one bad stretch of the atlas goes straight into its estimate. On the final challenge the log of the `_c1` run shows it: the estimate agreed with the map agent's localiser until tick 51, where ORB-SLAM3 accepted a relocalisation on a wrong place and the estimate jumped 1.8 m, leaving it 1.7 m from the map agent's localiser; for the rest of the run it stayed between about 1.1 and 1.9 m from it, and 492 of the 1,466 ticks were in ORB-SLAM3's RECENTLY_LOST state. On the practice recording the builds disagree with one another (the frame poses of `_a1` and `_a3` differ from `_a2`'s by a median of 1.1 and 1.2 m, mostly on the right of the maze), so the same agent succeeds on one build and fails on the others.

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The bindings are compiled from `third_party/orbslam3_py`, which needs a C++14 compiler, CMake, Eigen3 (3.3 or later), OpenCV 4, Boost.Serialization and OpenSSL. On Debian or Ubuntu:

```sh
sudo apt install build-essential cmake libeigen3-dev libopencv-dev libboost-serialization-dev libssl-dev
uv sync --extra gtsam --group orbslam-py
```

`--extra gtsam` is the map agent's optional pose-graph backend; `--group orbslam-py` builds and installs the bindings (a few minutes). If the libraries are not system-wide, point `CMAKE_PREFIX_PATH` at their prefix.

The ORB vocabulary is not in the repository (it is about 145 MB). Download `ORBvoc.txt.tar.gz` from the `Vocabulary` folder of [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) and extract it to `source/orbslam_nav/vocab/ORBvoc.txt` (git ignores that folder):

```sh
mkdir -p source/orbslam_nav/vocab
tar -xzf ORBvoc.txt.tar.gz -C source/orbslam_nav/vocab
```

The floor mask is `data/floor_mask.npz`, as for the map agent. For a hosted run copy `.env.example` to `.env` and set `VIS_NAV_API_KEY` and `VIS_NAV_CHALLENGE`.

## Build an atlas

The recording is `data/<id>/traj_*` with `target.jpg`. The evaluations compare an atlas with the map agent's poses, so first make the map agent's caches (offline, no session):

```sh
uv run source/map_agent.py --test-local --data data/<id>
```

Then the atlas:

```sh
uv run source/orbslam_nav/build_map.py --data data/<id>
```

This maps the routes with a global bundle adjustment of the final map and writes `orb_atlas.osa` and `orb_map.npz` to `data/<id>/` (it stops if they exist: `--rebuild` redoes them). It took 372 s for 27,760 frames of `8869523a7415`; `--serial` (a frame only when mapping, loop closing and bundle adjustment are idle) took 847 s for 27,093 frames of `fa948e96c322`. `--suffix _x` (or `$ORB_CACHE_SUFFIX`) keeps a variant beside the default: every cache file of an atlas (`orb_atlas`, `orb_map`, `orb_vlad`) carries it, and the tools read the variant of `$ORB_CACHE_SUFFIX`.

## Run the agent

```sh
# Offline: load the atlas and the planner, place the goal; no session.
uv run source/orbslam_nav/orb_map_agent.py --test-local --data data/<id>
# Hosted: connects to the challenge server and spends an attempt.
uv run source/orbslam_nav/orb_map_agent.py --challenge <id> --data data/<id>
```

`--atlas-suffix _x` picks a variant. **The hosted command connects to the challenge server and may consume an attempt.** Run `--test-local` first and check the goal: it prints, per target view, the frames retrieved and their inliers, the pose, whether the view is in the group that voted, and which method placed the goal.

Each run is logged (`--no-log` turns it off) to `results/runs/<challenge>/<timestamp>/`: `images/<tick>.png` and `events.jsonl`, `source/map_agent.py`'s row per tick plus the ORB-SLAM3 state, tracked points and map id, where the pose came from (`orb` or `dead_reckoning`; with the hybrid localiser `orb_fix`, `orb_odometry` or `dead_reckoning`), the relocalisation attempted on the frame (candidate keyframes and maps, inliers, accepted), the fix gating's verdict (`accepted`, `held`, `rejected`; the default localiser has no gating and takes every ORB-SLAM3 pose) and the plan's length; and `setup.json`: the atlas and its maps and keyframes, and how the goal was found. `source/eval/eval_orb_runlog.py` reads them.

## Evaluations

All offline. Most compare an atlas with the map agent's poses (`map_graph.npz`, made by `source/map_agent.py --test-local`); a few need a recording with ground truth (`poses.json`).

| Script | What it does |
|---|---|
| `source/eval/eval_orb_runlog.py --log <run> --data data/<id> [--slide]` | replays a run log's frames through the map agent's localiser, aligns it to the ORB estimate at the spawn, plots both over time and top-down with the relocalisations, rejected fixes and the goal, and reports when and where they first part by more than 0.2 m |
| `source/eval/eval_orb_path_check.py --data data/<id> --suffix _c1 _c2` | the atlas against the map agent along the planned path to the goal: residuals, spawn offset and goal difference |
| `source/eval/eval_orb_frame_fit.py`, `source/eval/eval_orb_overlay.py` | a floor-plane Sim(3) fit of an atlas's frame poses to the map agent's, and plots of builds aligned onto a reference build |
| `source/eval/eval_orb_events.py --data data/<id> --suffix _s1 --log <log> --out <png>` | each loop closure and merge of a build (`$ORB_SIM3_LOG`) as real or false, with the correction, the inliers and the residual plot |
| `source/eval/eval_orb_map.py`, `source/eval/eval_orb_offsets.py`, `source/eval/eval_orb_consistency.py` | keyframe error against ground truth, and route-to-route offsets and the frame poses' consistency with the keyframes |
| `source/eval/eval_orb_cba.py`, `source/eval/eval_orb_heading.py`, `source/eval/eval_orb_reproj.py` | the constrained bundle adjustment before and after, the heading score of keyframe yaws, and the reprojection score of an atlas |
| `source/eval/eval_orb_revisits.py` | how many true revisits an atlas already links (the headroom of offline loop closing) |
| `source/eval/eval_orb_goal.py`, `source/eval/eval_orb_agent.py` | goal placement and the agents in the simulator, scored by the challenge's card |
| `source/eval/eval_orb_synthetic.py` | synthetic corridor sequences S1–S6, monocular against RGB-D with the true and the image depth: the map scale and the keyframe error |

To record a build's events: `ORB_SIM3_LOG=<file> uv run source/orbslam_nav/build_map.py --data data/<id> --suffix _x`.

```sh
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```

`tests/orbslam/` tests the depth, the frames, the goal combination, the constrained bundle adjustment, the odometry's missing cases and the localiser adapters.

## Flags and defaults

The defaults are the final-challenge configuration.

| Where | Flag | Default | Effect |
|---|---|---|---|
| `source/orbslam_nav/orb_map_agent.py` | `--orb-hybrid` | off | the hybrid localiser: `map_agent`'s localiser (wall view, fix gating) with ORB-SLAM3 odometry (a temporary map) as the prediction and ORB-SLAM3's atlas localisation as the fix; off: ORB-SLAM3's localisation on the atlas, the last pose advanced by the action's motion when it fails |
| | `--goal-method {frames,reloc}` | `frames` | votes of the views (relocalisation, then the best single view, when no two agree) / the photos relocalised on the atlas |
| | `--atlas-suffix` | none | the atlas variant |
| | `--no-log` | log on | |
| | `--test-local` | off | no session |
| `OrbMapAgent(...)` | `nav_mapping` | `False` | the localiser in mapping mode, which keeps the atlas and relocalises once lost |
| `source/orbslam_nav/build_map.py` | `--global-ba / --no-global-ba` | on | a global bundle adjustment of the final map (20 iterations) |
| | `--serial` | off | one frame at a time with the other threads idle |
| | `--offline-loops` | off | offline loop closing instead (suffix `_loops`) |
| | `--suffix`, `--rebuild` | none, off | |
| `source/orbslam_nav/constrained_ba.py` | `--priors`, `--iterations`, `--sigma-*` | all, 20, 0.01 m / 1° / 1° / 2° | a post-pass, output suffix `_cba` |
| `source/eval/eval_orb_agent.py` | `--agent` | `orb_map` | `orb`: the keyframe-graph agent |
| | `--oracle-pose`, `--oracle-goal`, `--nav-mapping`, `--orb-hybrid` | off | the true pose, the true goal, as above |
| `source/eval/eval_orb_runlog.py` | `--threshold`, `--slide`, `--jump-tick` | 0.2 m, off, the accepted relocalisation with the largest step | |
| ORB-SLAM3 settings | `System.KeepLoadedMapActive`, `Tracking.RelocaliseAllMaps`, `Tracking.LocalisationAlwaysRelocalise` | 1, 1, 1 in the agent (`config.LOCALISE_FLAGS`); 0 in the library | build with `RelocaliseAllMaps` 0 (`config.BUILD_FLAGS`) |
| | `Tracking.NoNewMapOnLoss`, `Tracking.LogGeometry`, `Tracking.LogRelocalization`, `Tracking.SearchRadiusScale` | 0, 0 (1 in the agent, for the tracked points), 0, 1 | see `third_party/orbslam3_py/README.md` |
| environment | `ORB_CACHE_SUFFIX`, `ORB_SIM3_LOG` | unset | the atlas variant; a file for the event log of a build |

## Limitations

- Builds of one recording differ from run to run, and a build can contain false loop closures and merges that shift whole stretches of a route (see Results). Check an atlas with `source/eval/eval_orb_path_check.py` and `source/eval/eval_orb_events.py` before a hosted run.
- The map is metric only through the depth read off the images; the monocular mode is not used (its scale decays).
- A relocalisation on a repetitive place can be wrong and is taken as it comes: the default localiser has no gating on ORB-SLAM3's poses.
- The hosted results are single trials. The reference for the offline checks is the map agent, not ground truth.

## Credits and licence

[ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) (Campos, Elvira, Gómez Rodríguez, Montiel and Tardós, "ORB-SLAM3", IEEE Transactions on Robotics, 2021) is vendored in `third_party/orbslam3_py` with its dependencies DBoW2, g2o and Sophus, under their own licences (their files are kept as they are); the pybind11 bindings and the patches are in the same folder. The idea of keeping a loaded atlas's map active to localise on it comes from the ORB-SLAM3 fork of the Universal Manipulation Interface, [`cheng-chi/ORB_SLAM3`](https://github.com/cheng-chi/ORB_SLAM3) (Chi et al., "Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots", RSS 2024). The pose-graph backend is [GTSAM](https://gtsam.org/).

**The vendored ORB-SLAM3 code and the vocabulary `ORBvoc.txt` are GPL-3.** The bindings link ORB-SLAM3, so a build of them is covered by it too. The repository has no licence file of its own.

The goal photos are matched with [SIFT](https://doi.org/10.1023/B:VISI.0000029664.99615.94) and [VLAD](https://doi.org/10.1109/CVPR.2010.5539969) and placed by PnP, and the map agent's planner is Dijkstra over a place graph. These are established methods, not claims of invention.
