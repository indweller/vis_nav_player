# orbslam3_py

ORB-SLAM3 v1.0 (UZ-SLAMLab, commit 0df83dd) with opt-in settings and Python bindings
(pybind11, monocular and RGB-D). No viewer: Pangolin is replaced by `stubs/`.

Build needs Eigen3 >= 3.3, OpenCV 4, Boost.Serialization, OpenSSL and a C++14 compiler. Point
`CMAKE_PREFIX_PATH` at a prefix if they are not system-wide. Install with
`uv sync --group orbslam-py` from the repository root (or `uv pip install third_party/orbslam3_py`). The vocabulary is not in the repo.

## Settings (in the ORB-SLAM3 YAML; all default to upstream behaviour)

| key | effect |
|---|---|
| `System.KeepLoadedMapActive: 1` | after loading an atlas, no `CreateNewMap()`; the map with most keyframes is current; the first frames relocalise (localization mode: LOST, mapping mode: RECENTLY_LOST until the timeout) instead of monocular initialisation. In localization mode a LOST state never resets or forks the map. |
| `Tracking.RelocaliseAllMaps: 1` | relocalisation candidates come from every map; on success the atlas changes to the candidate's map. |
| `Tracking.NoNewMapOnLoss: 1` | in mapping mode a LOST state keeps the map and relocalises (every frame) instead of starting a new map. |
| `Tracking.RecentlyLostTime: 3.0` | seconds in RECENTLY_LOST before LOST (monocular; upstream hard-codes 3.0). |
| `Tracking.LocalisationAlwaysRelocalise: 1` | in localisation mode RECENTLY_LOST is treated as LOST: the frame is relocalised at once. |
| `Tracking.SearchRadiusScale: 1` | scale of the local-map search radius (the synthetic corridor tests use 3). |
| `Tracking.LogGeometry: 1` | `tracking_geometry()` is filled every frame (matched, tracked and projected points). |
| `Tracking.LogRelocalization: 1` | one `RELOC ...` line on stdout per relocalisation attempt (`last_relocalization()` needs no setting). |

Environment: `ORB_SIM3_LOG=<file>` appends one line per created keyframe (`kf`: id, map, time, Tcw), per
loop closure and merge (the correction applied, the candidate's projection matches `bow` and the
coincidences `coinc`), and the consistency score before and after each loop, merge and global BA
(`cons`). Without it nothing is logged.

Also: atlas paths starting with `/` are no longer prefixed with `./`.

## Python

`orbslam3_py.System(vocabulary, settings, load_atlas="", sensor=Sensor.MONOCULAR)`: `track_monocular(img, t)` (Tcw 4x4 or None),
`track_rgbd(img, depth, t)` (`Sensor.RGBD` only; depth HxW float32, metres, 0 unknown; the settings need `Camera.bf`, `ThDepth`, `DepthMapFactor`),
`tracking_state()`, `activate/deactivate_localization_mode()`, `change_dataset()`,
`is_local_mapping_idle()`, `list_maps()` -> [(id, keyframes, points)], `current_map_id()`,
`set_active_map(id)`, `get_all_keyframes()` -> (map_ids, timestamps, Tcw[N,4,4]),
`get_all_map_points()` -> (map_ids, xyz[N,3]), `get_trajectory()` -> (timestamps, map_ids, Tcw[N,4,4]) of every tracked frame (reference keyframe pose composed with the relative pose, as `SaveTrajectory`), `global_ba(iterations=10)` (global bundle adjustment of the current map, applied; local mapping idle), `save_atlas(path)` / `load_atlas(path)` (`<path>.osa`;
`load_atlas` restarts the system from that atlas), `shutdown()`.
Also: `get_frame_pose()` (what the last frame returned, whatever its state), `tracking_geometry()` (needs
`Tracking.LogGeometry`), `last_relocalization()` (the last attempt: frame, candidate keyframes and maps, PnP
inliers, accepted, map), `keyframe_db_stats()`, `is_loop_closing_idle()`, `is_running_gba()`, `get_graph()`
and `shared_points(a, b)` (covisibility, loop edges, shared map points), `offline_loop_closing(...)` (loop
closing of the final map, with a global BA), `constrained_global_ba(priors, iterations)` (a global BA with
height, pitch, roll and heading priors per keyframe), `consistency()` (the reprojection chi2 of the maps).
Module level: `cull_counters()` (`map_point_culling`, `keyframe_culling`, `created`), `reset_cull_counters()`.
