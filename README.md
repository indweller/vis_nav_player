# Visual navigation: a COLMAP map for the map agent

An offline structure-from-motion model and a camera-only controller navigate a robot from a starting pose to the pose shown in four target photographs. The model is built with COLMAP (pycolmap) from the exploration pictures, constrained by what is known of the maze: level cameras at a fixed height, walls along the axes, and the exploration actions. At runtime the map agent's planner, localiser and homing run on that model, and each camera frame is placed on it by PnP. Results are in [Results](#results): the pure COLMAP map scored 9/10 on the practice 21×21 maze and 8/10, then 10/10, on the practice 41×41 maze. On the final challenge it did not reach the goal (0/10, aborted at 7,984 steps), because its passes are misaligned. A map that takes the map agent's pose graph as priors scored 10/10 on both practice mazes. Results are single hosted trials, not success-rate estimates.

The exploration data has no ground-truth trajectories. Poses, paths and reconstructed maps are estimates.

## Two maps and one agent

1. **Pure COLMAP map** — `source/colmap_nav/build_model.py`, `source/colmap_nav/manhattan_mapper.py`: every third frame (`config.frame_stride`; every frame when a step is 0.05 m or longer) becomes an image. COLMAP SIFT (CPU, 4096 features) is matched sequentially (10 neighbours) and spatially (20 neighbours within 1 m by the map agent's poses), and the global mapper builds the model. `manhattan_mapper.py` then aligns it to the map agent's frame (alignment A: z up, metric scale, cameras at 0.20 m), sets every camera's rotation from the image's Manhattan angle, and runs 3 rounds of bundle adjustment with the rotations fixed and 2 with them free. Every round has the height (0.20 m / 0.005 m) and level (0.5°) residuals. `--point-bound` adds a bound on the height of 3D points (0 to 0.30 m), and `--action-priors` adds priors from the exploration actions (turn-only pairs stay put, FORWARD pairs advance by the calibrated step).
2. **Pose-graph-prior map** — `source/colmap_nav/prior_mapper.py`: the same database's matches are triangulated from the map agent's frozen poses, then bundle adjusted with priors on each image's x, y (0.03 m) and yaw (2°), the height and level residuals, and the point-height bound. The passes keep the map agent's consistency, and COLMAP refines the points.
3. **Agent** — `source/colmap_nav/colmap_map.py`, `source/colmap_nav/colmap_map_agent.py`: `ColmapMap` keeps each registered image's planar pose, VLAD and the keypoints that have a 3D point, plus an occupancy grid of the 3D points. `ColmapMapAgent` is `map_agent.MapAgent` with a `PlaceGraph` over the model's images (an extra link needs 15 SIFT epipolar inliers, `--place-every k` keeps every k-th image) and a localiser whose fix is a PnP on the model's 3D points with the fixed camera. The goal is placed by PnP of each of the four views. The start is fixed by PnP of the first frame; if the first tries fail, by a fix over all images. Prediction, gating, homing and check-in are the map agent's.

The model's frame is the map agent's (its start pose is (0, 0, 0)). The pure map still uses the map agent's map: its poses choose the image pairs (the spatial matching) and one Sim(3) fit to them sets the model's frame and scale. The map agent's caches (`map_graph.npz`, `motion.json`, and for the agent the SIFT sidecars) are needed to build the model and to run the agent.

## Results

| Hosted run | Map | Score | SPL | Steps | Distance error | Heading error |
|---|---|---:|---:|---:|---:|---:|
| Practice 21×21 (`d86a8f47a756`) | Pure, `--place-every 2` | 9/10 | 0.880 | 592 | 0.0592 m | 5.34° |
| Practice 21×21 | Pose-graph priors, `--place-every 2` | 10/10 | 1.00 | 522 | 0.04 m | 2° |
| Practice 41×41 (`fa948e96c322`), first run | Pure, `--place-every 2` | 8/10 | 0.778 | 1,102 | 0.0794 m | 4.18° |
| Practice 41×41, second run | Pure, `--place-every 2` | 10/10 | 0.986 | 869 | 0.0594 m | 0.75° |
| Practice 41×41 | Pose-graph priors, `--place-every 2` | 10/10 | 1.00 | 652 | 0.05 m | 5° |
| Final (`8869523a7415`, run `8d37f3200a07`) | Pure, `--place-every 2` | 0/10: aborted without reaching the goal | — | 7,984 | — | — |

The scores are the SDK's. The final run was aborted at 7,984 steps without reaching the goal, with 11 lost events and 382 of 1,597 fixes not placed. The second 41×41 run is the same map as the first, with later agent fixes. The pose-graph-prior map was not built for the final challenge.

**Why the pure map fails on the final challenge.** The global mapper does not hold the three passes together: each pass is locally right, but the passes sit misaligned against each other, so the planner's links, the PnP fixes and the goal placed from one pass disagree with the route of another. On the final maze the agent had 11 lost events and 382 of 1,597 fixes not placed. Priors from the map agent's pose graph tie the passes to one frame, and both practice mazes were then solved 10/10. Whether it closes the final maze is untested. `compare_maps.py` measures the misalignment (below).

## Install

Use [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```

`uv sync` installs pycolmap and pyceres with the rest of the project. Copy `.env.example` to `.env` and set `VIS_NAV_API_KEY` and `VIS_NAV_CHALLENGE`.

## Build the maps

The recording is `data/<id>/traj_*` with `target.jpg`. First make the map agent's caches, which the model's frame and the agent need (offline, no session):

```sh
uv run source/map_agent.py --test-local --data data/<id>
```

The pure map (each step reads the previous one's `sparse/` folder in `data/<id>/colmap/`):

```sh
uv run source/colmap_nav/build_model.py --data data/<id> --mapper global
uv run source/colmap_nav/manhattan_mapper.py --data data/<id> --point-bound --action-priors
```

The result is `sparse/global_manhattan_bound_actions/0`. Build times (`build_model.py`, then `manhattan_mapper.py`): about 1 min + 5–6 min on the 21×21 recording, about 5 + 27 min on the 41×41, and about 5 + 17 min on the final (9,255 images). `build_model.py --mapper both` also runs COLMAP's incremental mapper.

The pose-graph-prior map, on the same `database.db`:

```sh
uv run source/colmap_nav/prior_mapper.py --data data/<id>
```

The result is `sparse/mapagent_prior/0`.

## Run the agent

```sh
# Offline: load the model, build the planner, place the goal; no session.
uv run source/colmap_nav/colmap_map_agent.py --test-local --data data/<id> --model mapagent_prior --place-every 2
# Hosted: connects to the challenge server and spends an attempt.
uv run source/colmap_nav/colmap_map_agent.py --challenge <id> --model mapagent_prior --place-every 2
```

`--model` is the `sparse/<model>/0` to navigate on (default `global_manhattan_bound`; use `global_manhattan_bound_actions` for the pure map above). `--place-every 2` keeps every second image as a place and is the setting of the runs above; the planner's links are cached in `data/<id>/colmap/links_<model>_p<k>.npz`. `--no-viewer` and `--no-browser` run it headless. The agent also takes the map agent's `Config` flags. A run is logged to `data/logs/colmap/<id>/<timestamp>/`.

**The hosted command connects to the challenge server and may consume an attempt.** Run `--test-local` first and check that the goal and the plan look right.

## Evaluations

```sh
uv run source/eval/compare_maps.py --data data/<id> --model global_manhattan_bound_actions
uv run source/eval/eval_colmap_run.py --log data/logs/colmap/<id>/<timestamp> --data data/<id>
```

`compare_maps.py` aligns a model to the map agent's frame and prints (a) the alignment's scale and inlier fraction and the per-image position and yaw difference, (b) the error of the model's distance for image pairs from different passes that are close by the map agent's poses, (c) a referee: a rigid relative pose fitted on the two frames' wall points for database pairs from different passes, against each map's. It writes `results/colmap/<id>/compare_<model>.png`. `eval_colmap_run.py` reads a run log: ticks by mode, replans, fixes and lost events, offline plans from the spawn to the run's goal, and the images whose pose is far from the map agent's. It writes `results/colmap/<id>/run.png`.

```sh
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```

`tests/test_colmap_nav.py` tests the alignment helpers.

## Limitations

- The pure map is not independent of the map agent's map: its poses choose the image pairs (spatial matching), and one Sim(3) fit to them sets the frame and the scale. The planner's links also come from the map agent's caches.
- The pure map's global mapper is not repeatable between runs.
- The practice results are single trials. The final challenge has no completed run for any COLMAP map.

The project uses [COLMAP](https://colmap.github.io/) through [pycolmap](https://github.com/colmap/colmap) and [Ceres](http://ceres-solver.org/) through pyceres, with [SIFT](https://doi.org/10.1023/B:VISI.0000029664.99615.94), [VLAD](https://doi.org/10.1109/CVPR.2010.5539969) and PnP. These are established methods, not claims of invention.
