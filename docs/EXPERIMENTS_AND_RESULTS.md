# Experiments, results and limitations

The exact actual-challenge SDK result is in [actual_completion.json](evidence/actual_completion.json); [sanitized observation telemetry](evidence/actual_observations.jsonl) excludes raw frames and filesystem paths. Session `ad6c55a68ada`, job `a8300817-0274-4e22-b615-d2b4c1eadeb3`; 1 of 3 attempts was recorded as used. SDK result: PERFECT, 10/10, SPL **0.963265306122449**, 980 steps, position error **0.029607325829261153 m**, heading error **5.228704641284117°**, check-in reason `homed`. It recorded 981 observations and no manual actions. The result's SDK `think` reports 24.621 ms mean, 68.012 ms p95 and 4017.097 ms max; these SDK values have a different accounting scope from local act timings.

| Hosted run | Map | Manual actions | Points | SPL | Steps | Distance m | Heading ° |
|---|---|---:|---:|---:|---:|---:|---:|
| Practice 4 | SciPy | 0 | 10/10 | 1 | 741 | 0.04699 | 4.07 |
| Practice 5 | GTSAM | 0 | 10/10 | 1 | 646 | 0.04749 | 2.70 |
| Practice 6 | GTSAM | 54 | 10/10 | 1 | 677 | 0.03109 | 3.37 |
| Actual | GTSAM | 0 | 10/10 | 0.963265 | 980 | 0.029607 | 5.2287 |

Practice 6's manual actions comprise 15 forward and 39 left actions. Practice runs are not controlled trials of solver effects and the actual environment differs. The actual SDK score and errors are authoritative server values; the map, estimated trajectory and local event counts are not ground truth. No generalization of perfect performance to unseen mazes follows from these runs.

## Actual run telemetry

- Complete recording: 981 observations/images, 980 movement actions and one CHECKIN. The returned action events count 472 FORWARD, 268 LEFT, 237 RIGHT, 3 BACKWARD and 1 CHECKIN.
- 225 accepted localization statuses, 2 held, 36 observations marked lost; 1 initial plan and 4 periodic replans. These are event counts, not independent global accuracy measurements.
- 0 wall-guard flags and 0 recovery-count events; 74 home-mode observations. All 981 observation records were in auto mode. Final CHECKIN was `homed`.
- Local `act_ms` median 7.34 ms, p95 approximately 66.29 ms; this differs from SDK `think` measurements. The local observation window was approximately 43.09 s and is **not** a measured whole-session wall-clock duration.
- [Estimated path versus initial plan](figures/04_actual_hosted_trajectory.png) is derived from local telemetry, not simulator truth. [Camera/dashboard](figures/05_actual_camera_dashboard.png) reconstructs a static display from an actual synchronized camera frame and recorded telemetry, rather than claiming a screenshot.

## Reconstruction and ambiguity

Practice GTSAM: 27,093 exploration frames, 5,420 nodes, 320×320 at 0.05 m, 9.153 m initial route. Recorded pipeline stage total 558.148 s; graph solve approximately 2.5 s. Actual GTSAM: 27,760 frames, 5,553 nodes, 312×312 at 0.05 m, 14.43869 m route, 119 waypoints and stage total 519.997 s. The runs and optimizers are not controlled timing comparisons. Inspect the `summary.json` files and graph/route arrays under [artifacts/exports](../artifacts/exports/).

Before the actual run the next-ranked goal candidate lay approximately 4.42 m from the selected goal. Forty of 118 offline route segments intersected occupied cells under the recorded audit; every one was a consecutive exploration edge, while all verified shortcuts and start/goal attachments were clear. A hit-only map can mark false positive walls. These are uncertainty indicators, not proven collisions, and the successful run does not show they never matter elsewhere.

Earlier offline reliability experiments found that progress recovery could rescue stalled cases, while candidate relocalization fixes sometimes accepted wrong places. The original geometry baseline and Recovery C experiments are not equivalent systems. The final system uses validated Recovery C, not rejected relocalization experiments. More diverse trials and independent ground truth would be required to quantify robustness.

The consolidated publication replayed 40 actual recorded frames through the successful local source and the integrated source, producing identical actions and estimated poses, with network blocked. This is a limited regression check, not proof that all possible inputs are equivalent. The source/action path and parameters were not intentionally changed.
