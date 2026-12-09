# ALOHA experimental fairness audit

The original [96-run evaluation](ALOHA_ENGINEERING_EVALUATION.md), [CSV](evidence/aloha_ablation_results.csv), [benchmark](aloha_engineering_benchmark.py) and [figure](evidence/aloha_ablation_chart.png) remain available. The original CSV reproduced exactly after extracting controller helpers shared by the two benchmarks. The live interface still defaults to C4. The new results are a separate simulated study.

## Baseline, motion and seed

**C1 is the baseline.** It gives us a reference for what the robot does with the simplest mapping. We subtract the neutral hand position and multiply each signed axis by the same gain, 0.55. The result is a Cartesian displacement for the simulated gripper. C1 shares calibration, IK, model bounds and physics with the other conditions and has neither the optional filtering nor the joint-command rate limit. Using C1 vs. C2 isolates the mapping bundle when extra controls are off. Using C1 vs. C3 isolates the control bundle for the basic mapping. Use the corresponding C3 vs. C4 and C2 vs. C4 comparisons to see whether the effects depend on the other factor.

The **scripted motion** is a 24-update linear ramp, followed by a hold at an explicit endpoint. Python supplies the hand features. MuJoCo computes actual robot movement after the code runs mapping and IK and sends commands to its servos. The **seed** controls the sequence of random noise added to some hand-input samples. It does not generate the ramp, select the target, or move the robot directly.

## Methodology audit

| Concern | Assessment |
| --- | --- |
| Target-selection bias | **Valid.** Fixing both a common input and an intended target makes error depend in part on gain compatibility. For the original depth task, 0.19 requests 104.5 mm with basic mapping and 53.2 mm with improved mapping before clipping, versus a 75 mm target. The diagonal and edge endpoints also have different nominal gaps. Identical input is still a useful protocol for comparing command transformation. |
| Workspace-edge concentration | **Valid.** All original basic-mapping failures occurred on one task. The scripted edge input requests more lateral and depth displacement with the basic rule. Follow-up nominal-goal gaps, actual site error, final goal residual, and joint-bound counts help distinguish input alignment from a servo or IK effect. |
| Success tolerance | **Valid.** A 50 mm sphere is a project setting. The fixed 1 s dwell is now evaluated at 25, 40 and 50 mm from each actual trajectory. |
| Noise | **Valid.** The original seed establishes reproducibility for one realization. Repeated seeds and stronger synthetic perturbations broaden the controller stress test. That perturbation is not a MediaPipe error model. |
| Mapping components | **Valid.** The original factor tests a bundle. The supplementary sequence adds gains, relative clipping and world clipping in order. These are incremental contrasts in that sequence, not a full factorial test of every interaction. |
| Filter versus rate limit | **Valid.** An additional full 2×2 isolates each feature on the same improved mapping and exposes interactions in that setting. |
| Delay | **Partially valid.** The original 5 mm crossing is useful as simulated motion-onset delay. Ramp timing and threshold affect it. We report 2, 5 and 10 mm thresholds and a clean step-input control test. |
| Smoothness | **Valid.** Hold RMS measures steadiness at the end of the run. The additional path-to-chord ratio addresses early movement efficiency and cannot characterize velocity smoothness, overshoot later in the run, or human effort. |
| Statistical reporting | **Valid.** Use explicit tasks and arm layouts, matched comparisons and the descriptive seed range. There is no operator sample or significance test. |
| Live and research claims | **Applicable as a reporting boundary.** The webcam setup had a qualitative left/right feasibility check. The benchmark does not estimate camera latency, empirical tracking noise, usability, human reaching performance, physical hardware performance or grasping. |

## Revised procedure

The original baseline and C1–C4 definitions are retained. We compare two input protocols:

- **Identical input** replays the original feature endpoints and targets, plus a beyond-limit case. Greater accuracy here means a mapping aligns better with this specific input-to-target pairing.
- **Matched intention** sets the same world target for all conditions. It computes the endpoint by dividing the anchor-to-target displacement by the controller's fixed gains, then lets native clipping run as usual. This is a predeclared analytic inverse without fitting to measured motion. The target offsets use the settled, measured gripper position, while the controller's neutral goal uses forward kinematics at neutral command angles. Gravity and servo tracking can separate those reference points. The CSV records the resulting nominal goal and whether it can represent the exact target. The original edge target and an extra +140 mm vertical target remain as stress tests. The common-task summary covers vertical, diagonal and depth. The +140 mm target is outside the improved mapping's displacement limit even if an actual simulated gripper gets within a forgiving tolerance.

Each protocol crosses four controllers, three arm layouts, five tasks and 21 input profiles for 2,520 primary runs. Each profile uses either clean input, original synthetic noise or twice its standard deviation. Original-scale noise standard deviations are 0.008, 0.018 and 0.008 signed feature units. White Gaussian samples are drawn at 30 Hz using independent generator seeds 485 through 494 per noise level. Each seed's standardized sequence is reused across corresponding conditions and protocols, and the higher level scales the same sequence. A bilateral trace draws independent values for the two sides. Reusing each seed across tasks supports paired sensitivity checks. It does not add independent operator or task samples.

All trials use the same 5 s horizon and settled neutral physics state. The revised benchmark holds the fingers at the common neutral command, so the comparison isolates arm reaching. The stock joint and actuator bounds remain enabled. Noise bypasses the perception pipeline. The supplementary tests include 20 clean bilateral mapping-component runs, 132 bilateral control-component runs and 12 clean step runs.

A reach counts at each tolerance if the actual end-effector samples span 1.0 s continuously inside the target sphere (31 samples at 30 Hz). Bilateral dwell uses both arms simultaneously. Final error includes failed runs and uses the worse arm. RMS hold jitter uses the final 60 samples around each arm's mean and takes the worse arm. Simulated motion-onset delay is time to projected 2, 5 or 10 mm movement toward the target, using the later crossing for dual arms. Early path-to-chord ratio uses travel over the first 24 updates divided by displacement attained in that interval. It excludes chords at or below 1 mm and takes the larger available ratio in dual-arm runs. It detects indirect paths and does not measure speed fluctuations. The CSV field named final actual-to-last commanded goal compares against the **last unfiltered mapped goal**.

```powershell
python aloha_fairness_benchmark.py evidence/aloha_fairness_rerun.csv
python aloha_fairness_benchmark.py evidence/aloha_fairness_rerun.csv --analyze --figure evidence/aloha_fairness_rerun.png
```

## Revised results

### Matched intention on common tasks

These results pool vertical, diagonal and depth across left, right and bilateral layouts. The table reports standard noise, with 90 runs per controller. Values are controller medians.

| Controller | 25 mm success | Final error (mm) | Hold jitter (mm RMS) | 5 mm onset (ms) | Early path-to-chord ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 90/90 | 17.42 | 4.08 | 167 | 1.189 |
| C2 | 90/90 | 17.35 | 2.76 | 167 | 1.099 |
| C3 | 90/90 | 17.08 | 2.56 | 233 | 1.039 |
| C4 | 90/90 | 17.02 | 1.61 | 233 | 1.022 |

All controllers also met the 40 and 50 mm criteria on all 90 standard-noise common runs. At 2× noise, C1 passed 88/90 at 25 mm and every other condition passed 90/90. All still passed at 40 and 50 mm. The original large mapping advantage in target error does not survive as a large advantage on these common matched goals. The sustained result is steadier holding and a more direct early path with the control bundle, with delayed onset. With 2× noise, median jitter for C2 and C4 was 5.90 and 3.90 mm, respectively. At clean common goals, C1 and C2 had the same 16.72 mm median error, and C3 and C4 had the same 17.62 mm median error.

### Task, layout and tolerance effects

Median terminal error in mm, pooled over all layouts and ten seeds at standard noise. Entries are C1 / C2 / C3 / C4.

| Task | Identical input | Matched intention |
| --- | --- | --- |
| Vertical | 4.56 / 3.71 / 3.91 / 3.18 | 17.04 / 16.82 / 16.88 / 16.73 |
| Diagonal | 38.37 / 8.81 / 39.02 / 8.44 | 18.16 / 18.00 / 17.76 / 17.86 |
| Depth | 30.81 / 22.08 / 29.94 / 22.38 | 17.39 / 17.07 / 16.83 / 16.96 |
| Workspace edge | 60.75 / 6.11 / 61.30 / 6.43 | 20.45 / 19.05 / 20.22 / 19.18 |
| Beyond Z limit | 15.26 / 50.86 / 15.13 / 50.79 | 16.79 / 50.81 / 16.70 / 50.74 |

Under matched intention, all four controllers passed 30/30 standard-noise workspace-edge runs at all three tolerances. Only C1 and C3 passed the beyond-Z stress task (30/30 each); C2/C4 passed 0/30 even at 50 mm. The mapping's exact nominal gap on the clean bilateral beyond-Z task was 34.74 mm, then its actual final error was about 51 mm. The cap limits attainable motion and the physics does not perfectly track the bounded goal. On common matched tasks, median C1 final errors were 17.15 / 17.41 / 18.30 mm for left/right/both and C4 errors were 16.59 / 17.02 / 17.26 mm. Bilateral aggregation uses the worse arm and has a stricter success criterion, so those differences do not identify human coordination effects.

For matched intention at 2× noise **including** both stress tasks, the counts at 25 / 40 / 50 mm were C1 **136 / 150 / 150**, C2 **119 / 120 / 120**, C3 **150 / 150 / 150**, and C4 **120 / 120 / 120** (each out of 150). Which conditions look better depends on which workspace demands are included. That is why stress results are shown separately from the common workspace.

The clean bilateral identical-input edge test had a 65.58 mm nominal gap for C1 and 25.66 mm for C2. Its C1 final position was 60.76 mm from the task target but 20.75 mm from its final mapped goal. Zero commanded joints touched their configured bounds during that test. With matched intention C1's nominal gap became zero and final error fell to 19.24 mm. These observations point to task-to-command mismatch as the major contributor to that original baseline miss. They do not rule out servo or IK tracking error.

### Paired variation and controls

On standard-noise matched common tasks, the paired median C2−C1 final-error difference was −0.31 mm. Seed-specific medians ranged from −2.73 to +0.08 mm. For C4−C3 it was −0.08 mm, ranging from −0.99 to +0.04 mm. The matched-intention accuracy ranking is therefore weak on these tasks. For C4−C2, the paired median jitter change was −1.11 mm and seed-specific medians ranged from −1.54 to −0.89 mm. The corresponding onset difference was +66.7 ms, with seed medians from +66.7 to +100.0 ms. These are descriptive ranges over ten seeds, not confidence intervals over operators or unseen tasks.

With the improved mapping fixed, the noisy bilateral control-component runs gave:

| Control | Final error (mm) | Jitter (mm RMS) | 5 mm ramp onset (ms) | 5 mm clean step onset (ms) |
| --- | ---: | ---: | ---: | ---: |
| Neither | 17.81 | 2.96 | 167 | 33 |
| Filter only | 17.26 | 1.71 | 233 | 67 |
| Rate limit only | 17.98 | 3.05 | 167 | 67 |
| Both | 17.26 | 1.71 | 233 | 67 |

All noisy component runs passed at 25 mm. Filtering accounts for the observed hold-jitter reduction on these ramps. Rate limiting alone did not lower median hold jitter, but its onset delay was visible on the clean step. The ramp and step also respond differently to the threshold. For example, the both-controls step medians at 2 / 5 / 10 mm were 67 / 67 / 100 ms, compared with 33 / 33 / 33 ms for neither. These are sampled thresholds, so small timing differences below one update are unresolved.

The clean bilateral edge component test went from **60.76 mm** final error with equal gains to **24.98 mm** with axis gains, then **6.87 mm** with relative clipping. World clipping left that case unchanged. This isolates incremental effects for that input only. The beyond-limit result shows that clipping can also cause a reach to fail. The supplementary comparisons do not establish interactions among the mapping components for all possible motions.

### Presentation finding

**Same input and same intended target answer different questions.** The original result showed that the improved mapping translated the selected input endpoints into goals closer to several selected targets. When each mapping was given an endpoint calculated for the same feasible goal, both mapped accurately enough to pass the tested common reaches. The repeatable engineering result is that filtering reduced noise-driven wobble on these ramps, at the cost of a later movement onset. The protected workspace can also reject larger intended reaches.

[Revised trial data](evidence/aloha_fairness_results.csv) · [Multi-panel figure](evidence/aloha_fairness_figure.png) · [Benchmark and analysis CLI](aloha_fairness_benchmark.py)
