# Presentation guide

## Problem and references

- **Slide:** Navigate from exploration and four goal photographs.
- **Say:** Learn an estimate of the environment offline, then use camera observations to reach and face the photographed goal. Ground-truth exploration trajectories are unavailable.
- **Use:** [Architecture](figures/01_architecture.png). Sources: README; GTSAM, SciPy, OpenCV and method references therein.

## Method: six functions

- **Slide:** Perception → localization → representation → goal → planning → homing.
- **Say:** SIFT/RootSIFT and geometric checks link views. The pose graph adjusts poses; occupancy and the place graph support navigation. Goal photographs provide the desired pose, and visual homing completes the task.
- **Use:** [Architecture](figures/01_architecture.png). Sources: `source/geometry.py`, `localiser.py`, `mapping.py`, `goal.py`, `planner.py`, `navigator.py`, `servo.py`.
- **Equation:** relative residual `Log(zᵢⱼ⁻¹(xᵢ⁻¹xⱼ))`; robust weighted residuals plus start priors. SciPy's component-wise and GTSAM's factor-wise Huber treatments differ.

## Method in figures

- **Slide:** From the map to a completed hosted run.
- **Left:** [Three optimized exploration trajectories](figures/02_actual_reconstruction.png).
- **Right:** [Initial plan and estimated hosted trajectory](figures/04_actual_hosted_trajectory.png).
- **Say:** The orange path is estimated from the controller's observations, not ground truth. Replanning points reflect recorded events.
- **Sources:** `artifacts/exports/actual_gtsam/`, `docs/evidence/actual_observations.jsonl`.

## Approaches tried and contributions

- **Slide:** Adaptive maps, Recovery C, and portable GTSAM integration.
- **Say:** We integrated adaptive occupancy bounds, guarded graph links, progress recovery and manual HOLD safeguards with established mapping/planning methods. The GTSAM adapter was based on teammate `prashanth`'s work; avoid presenting standard techniques as novel inventions.
- **Use:** [Practice reconstruction comparison](figures/07_practice_maps.png). Practice GTSAM pipeline total 558.15 s; its optimizer took about 2.5 s. Do not assert an uncontrolled end-to-end speedup.

## Results and failure analysis

- **Slide:** Actual challenge: 10/10, SPL 0.963265, 980 steps.
- **Say:** SDK errors were 2.96 cm and 5.23°. Three practice runs also scored 10/10; one contained 54 manual actions. The separate environments and conditions prevent a causal claim that GTSAM improved online speed.
- **Use:** [Results](figures/06_results.png), [real camera/dashboard reconstruction](figures/05_actual_camera_dashboard.png), [full table and evidence](EXPERIMENTS_AND_RESULTS.md).
- **Failure analysis:** 40 occupied-cell intersections were on consecutive exploration edges, and a competing goal candidate lay about 4.42 m away. The hit-only map cannot establish physical collision. Wrong-place relocalization and stalls motivated measured reliability work.

## Code and AI disclosure

- **Slide:** Reproducible implementation and verified evidence.
- **Say:** Refer to `source/mapping.py`, `frozen_map.py`, `goal.py`, `planner.py`, `localiser.py`, `navigator.py`, `map_agent.py` and `tools/hosted_manual/`. AI coding tools assisted work and analysis; SDK outputs and offline tests provide the evidence. The complete extent of earlier AI assistance is unknown.
- **Use:** [Figure index](figures/README.md), [artifact manifest](../artifacts/manifest.json), [results](EXPERIMENTS_AND_RESULTS.md).
