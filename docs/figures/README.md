# Figure index

All PNGs are generated at 240 dpi with `uv run --offline --no-sync python tools/make_presentation_figures.py`. The architecture is also available as SVG. Sources are committed derived map arrays under `artifacts/exports/`, actual telemetry and result under `docs/evidence/`, and the one authorized recorded frame at `docs/fixtures/actual_camera_000400.png`. No SDK session or full raw dataset is needed to regenerate them. Grid axes use metres in the reconstructed map frame; the plotted black cells are wall hits.

| Figure | Recommended slide | Source and caption |
|---|---|---|
| [01 architecture](01_architecture.png) ([SVG](01_architecture.svg)) | Method overview | Source code pipeline. Offline exploration and goal processing feed online planning, Recovery C and homing. |
| [02 actual reconstruction](02_actual_reconstruction.png) | Method in figures, left | Actual GTSAM occupancy array and all three optimized exploration trajectories. |
| [03 actual plan](03_actual_plan.png) | Planning | Actual offline goal and Dijkstra route: 14.439 m, 119 waypoints. |
| [04 actual hosted trajectory](04_actual_hosted_trajectory.png) | Method in figures, right | Actual perfect-score run: initial plan, controller-estimated traveled path and replan events; not ground truth. |
| [05 actual camera/dashboard](05_actual_camera_dashboard.png) | System demonstration | A real actual-run observation at sequence 400 and synchronized telemetry, reconstructed as a static dashboard; not a captured screenshot. |
| [06 hosted results](06_results.png) | Results | Three practice runs and the actual result. Practice 6 had 54 manual actions; goal/conditions differ. |
| [07 practice maps](07_practice_maps.png) | Approaches tried | Original SciPy and GTSAM practice reconstructions, not a controlled online speed comparison. |
