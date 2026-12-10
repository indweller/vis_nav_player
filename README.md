# Visual navigation: Recovery C and metric mapping

An offline map and a camera-only controller navigate a robot from a starting pose to the pose shown in four target photographs. The final actual challenge used an adaptive GTSAM map and Recovery C. Its **SDK result was 10/10, SPL 0.963265, 980 navigation steps, 0.029607 m position error and 5.2287° heading error**. It was autonomous, with no manual intervention. The result is a single hosted trial, not a general success-rate estimate. [Recorded result](docs/evidence/actual_completion.json) · [Results and limitations](docs/EXPERIMENTS_AND_RESULTS.md) · [Presentation guide](docs/PRESENTATION_GUIDE.md)

![System architecture](docs/figures/01_architecture.png)

The offline pipeline processes exploration routes and target photographs. Its output is a frozen metric map and a place graph. At runtime, the robot receives camera frames, localizes in that map, follows a Dijkstra route, uses visual homing, and checks in. The occupancy map records wall **hits**, not verified free space. Poses, paths and reconstructed maps are estimates; the exploration data contains no ground-truth trajectories.

## Six functions and source map

1. **Perception** — `source/geometry.py`, `source/mapping.py`, `source/vlad.py`: image features (SIFT/RootSIFT), floor masks, camera projection and wall observations produce frame-to-frame and map measurements. Camera calibration is fixed by `geometry.CAMERA`; the project uses a 0.05 m occupancy grid.
2. **Localization** — `source/localiser.py`, `source/frozen_map.py`: visual motion propagates the pose and retrieval/geometric matching provides corrections against stored exploration features. Motion calibration is data-derived and cached. The estimate is not ground truth.
3. **Environment representation** — `source/mapping.py`, `source/frozen_map.py`: visual odometry and geometrically checked loop closures form a pose graph; optimization adjusts its poses, and floor/wall projections create a square adaptive hit-only grid. GTSAM 4.3.0 is optional; SciPy remains the default.
4. **Goal localization** — `source/goal.py`: four views cropped from `target.jpg` are matched to the map using VLAD retrieval and geometric/multiview evidence to estimate goal position and yaw. Repetitive scenes can produce competing hypotheses.
5. **Planning and navigation** — `source/planner.py`, `source/navigator.py`, `source/map_agent.py`: consecutive exploration edges and visually verified shortcuts form a place graph; Dijkstra selects a route. Waypoint lookahead is 0.15 m, the graph shortcut radius is 0.25 m, and replanning is periodic or triggered by drift. Recovery C detects stalled progress and attempts a bounded recovery. The wall guard uses local perception.
6. **Homing and CHECKIN** — `source/servo.py`, `source/map_agent.py`: target-image matching helps align the final view and heading; homing uses configured tolerances and ultimately returns SDK CHECKIN. The user-facing launcher suppresses automatic stall-based QUIT and enters HOLD.

In a pose graph, a typical relative-pose residual is `r_ij = Log(z_ij⁻¹ · (x_i⁻¹ · x_j))`; optimization minimizes robust weighted residuals and route-start priors. The SciPy implementation applies its Huber loss to individual whitened residual components. The GTSAM adapter uses a robust noise model on each Pose2 factor; these objectives are not strictly identical. Both use the same observations and map-building pipeline, but their results need not be numerically identical. The fresh practice GTSAM map took 558.15 s of recorded pipeline stages and about 2.5 s in graph optimization; this is not a controlled full-map speedup comparison. See `optimise` and `optimise_gtsam` in `source/mapping.py`.

## Results

| Hosted run | Controller / map | Assistance | Score | SPL | Steps | Distance error | Heading error |
|---|---|---|---:|---:|---:|---:|---:|
| Practice 4 | Recovery C / SciPy | Autonomous | 10/10 | 1.00 | 741 | 0.04699 m | 4.07° |
| Practice 5 | Recovery C / GTSAM | Autonomous | 10/10 | 1.00 | 646 | 0.04749 m | 2.70° |
| Practice 6 | Recovery C / GTSAM | **54 manual actions** | 10/10 | 1.00 | 677 | 0.03109 m | 3.37° |
| Actual | Recovery C / GTSAM | Autonomous | 10/10 | 0.963265 | 980 | 0.029607 m | 5.2287° |

Practice conditions and goals may differ; this is not a controlled comparison of solver-driven performance. The actual offline map had an alternative goal candidate about 4.42 m away, and 40 of its 118 planned segments crossed cells marked occupied. All were consecutive exploration edges; verified shortcuts and attachments passed the recorded test. Hit-only wall detections can be false positives, so these flags do not establish physical collisions. The successful run does not resolve the uncertainty for every scenario.

![Actual hosted route](docs/figures/04_actual_hosted_trajectory.png)

## Install and retrieve the lightweight maps

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The validated environment used macOS arm64, Python 3.12.14, SDK 0.7.5, NumPy 2.5.2, SciPy 1.18.1 and GTSAM 4.3.0. Installation may contact package indexes, including the SDK index; the offline checks below do not contact the challenge server.

```sh
git clone --branch stavan https://github.com/indweller/vis_nav_player.git
cd vis_nav_player
uv sync --locked --extra gtsam
mkdir -p data
cp artifacts/floor_mask.npz data/floor_mask.npz
```

The compact derived maps and graphs are already in `artifacts/exports/`. Alternatively, download the [lightweight map archive](https://github.com/indweller/vis_nav_player/releases/download/v41x41-artifacts-1/41x41_map_geometry.tar.gz), verify its published checksum, and extract it:

```sh
curl -L -O https://github.com/indweller/vis_nav_player/releases/download/v41x41-artifacts-1/41x41_map_geometry.tar.gz
shasum -a 256 -c artifacts/SHA256SUMS
mkdir -p map_exports
tar -xzf 41x41_map_geometry.tar.gz -C map_exports
```

The approximately 6 MB archive includes occupancy grids and their adaptive bounds, optimized poses for every exploration frame, camera metadata, planning graphs, link verification, motion calibration, pose-graph constraints, estimated goals and routes. The actual GTSAM grid is 312×312 with 5,553 graph nodes; practice GTSAM is 320×320 with 5,420 nodes; the original practice SciPy grid is 318×318. Archive `MANIFEST.json` records per-file checksums and provenance. `artifacts/manifest.json` and `artifacts/inventories/` retain fingerprints of the original datasets and complete caches.

**The archive is for inspection, visualization and analysis; it is not a complete runtime frozen map.** It deliberately omits exploration images, route metadata files, target photographs, SIFT features, VLAD descriptors and their codebooks. The existing `FrozenMap` loader and hosted launcher require the omitted visual data and cannot load `map_geometry.npz` as a runtime cache. The figures can be regenerated from the checked-in lightweight artifacts and selected authorized camera frame without the raw dataset.

To run the exact validated hosted configuration, separately obtain the original raw dataset and the full matching caches via an authorized private transfer. Arrange raw data as `data/datasets/fa948e96c322/{traj_0,traj_1,traj_2,target.jpg}` and `data/datasets/8869523a7415/{traj_0,traj_1,traj_2,target.jpg}`; put the exact matching runtime cache files under `artifacts/cache/practice_scipy/`, `artifacts/cache/practice_gtsam/` or `artifacts/cache/actual_gtsam/`. `artifacts/manifest.json` lists the required files and SHA-256 values. Override roots with `VIS_NAV_DATA_ROOT` and `VIS_NAV_ASSET_ROOT`. The launcher refuses missing or mismatched inputs and makes an independent writable run copy; allow space for the inputs and caches plus a 2 GiB margin. The full runtime caches are not published in the release.

A fresh offline reconstruction can instead create a new full map from separately authorized raw data, including the omitted visual features. A new reconstruction is not guaranteed to reproduce the original cache bytes. The strict hosted launcher accepts only the recorded cache fingerprints, so a freshly reconstructed map that differs will be rejected rather than silently substituted.

## Offline checks and mapping

All commands in this subsection are offline and use no SDK session:

```sh
export PYTHONPATH="$PWD/source:$PWD/tools/hosted_manual:$PWD/tools/recovery_checkpoint"
uv run --offline --no-sync python -m pytest -q -p no:cacheprovider tools/hosted_manual
uv run --offline --no-sync python -m pytest -q -p no:cacheprovider tests tools/test_gtsam_integration.py tools/test_offline_mapping.py -k 'not test_reaches_checkin and not test_test_local_never_reaches_the_session and not test_calibrate_motion_measures_the_tick and not test_find_goal_places_a_goal_at_a_mapped_place and not test_find_goal_without_features_finds_nothing'
uv run --offline --no-sync python tools/hosted_manual/launch.py --offline-check --challenge actual --map gtsam
uv run --offline --no-sync python tools/make_presentation_figures.py
```

When the separately obtained full original runtime caches are available, the actual offline check copies and hashes the complete dataset and cache, loads the map without rebuilding, reruns goal localization and checks the recorded graph and route. It can take time and needs disk space. The tests for complete historical recording playback are skipped unless those private inputs are supplied. The command excludes simulator-rendering tests; in the publication environment the simulator reported that no compatible graphics adapter was available. A separate test that may create a session is also excluded.

To build a **new** independent map from authorized data (a computationally expensive operation, no server):

```sh
uv run --offline --no-sync python tools/offline_mapping.py \
  --data data/datasets/8869523a7415 \
  --workspace results/reconstructions/actual_new \
  --output results/reconstructions/actual_new/results/initial --solver gtsam
open results/reconstructions/actual_new/results/initial/occupancy_map.png
open results/reconstructions/actual_new/results/initial/map_with_route.png
```

For practice, substitute the practice data path and a separate workspace. Use `--solver scipy` for the original optimizer. To reuse matching caches, use the same workspace and a **new**, non-existing output directory. Source/environment fingerprint, solver and input identity must match. See `tools/offline_mapping.py --help`.

## Hosted launch and manual controls

**These commands connect to the challenge server and may consume attempts.** Only an authorized user should run them; actual challenge 8869523a7415 has a three-attempt restriction. Preflight runs first and the operator must acknowledge actual-map uncertainties and explicitly approve a reservation. The practice policy is checked; an unknown limit requires explicit confirmation. Never infer that a run is attempt-free.

```sh
# Practice with the original SciPy map; --map scipy is the default.
uv run --offline --no-sync python tools/hosted_manual/launch.py --viewer
# Practice with the GTSAM map.
uv run --offline --no-sync python tools/hosted_manual/launch.py --viewer --map gtsam
# Actual restricted challenge, explicitly GTSAM.
uv run --offline --no-sync python tools/hosted_manual/launch.py --viewer --challenge actual --map gtsam
# After an actual run, completely offline:
uv run --offline --no-sync python tools/hosted_manual/analyze.py --latest --challenge actual --map gtsam
```

The official SDK window and the local Pygame dashboard display one SDK session; only the controller issues robot actions. The local dashboard shows exploration paths, active planned route and accumulated estimated travel. A display crash in manual mode enters HOLD; restart from the terminal and explicitly rearm. Terminal `QUIT YES` requests a server abort; the outcome is not independently guaranteed. Hosted automatic stall-based QUIT is suppressed. Logger, transport, viewer and time-limit safeguards are described in `tools/hosted_manual/`.

| Input | Meaning |
|---|---|
| `M` | Enter manual mode or explicitly rearm after HOLD |
| Arrow keys | Manual movement while armed |
| `A` | Return to autonomous navigation |
| Terminal `RESTART` | Restart local dashboard; rearming is still required |
| Terminal `QUIT YES` | Explicitly request abort; outcome depends on SDK/server |

## Evidence, attribution and limitations

[Figure index](docs/figures/README.md) includes captions, source paths and regeneration instructions. [Experiment notes](docs/EXPERIMENTS_AND_RESULTS.md) separate SDK measurements from local estimates. GTSAM work was adapted selectively from teammate `prashanth`'s contribution; Recovery C is based on checkpoint `32dd7b3b409f62e59e8479fdd44d2a5c178c7036`. AI coding tools assisted implementation, testing, documentation and analysis in the documented workflow; the reported official results come from recorded SDK output. The complete extent of AI assistance in earlier work is not independently established.

The project uses [GTSAM](https://gtsam.org/), [SciPy](https://scipy.org/), [OpenCV](https://opencv.org/), and the course SDK; methods include [SIFT](https://doi.org/10.1023/B:VISI.0000029664.99615.94), [VLAD](https://doi.org/10.1109/CVPR.2010.5539969), robust pose-graph optimization, and Dijkstra graph search. These are established methods, not claims of invention. Redistribution of other course datasets or recordings requires the appropriate authorization.
