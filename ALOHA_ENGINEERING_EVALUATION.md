# ALOHA engineering evaluation without participant recruitment

The primary experiment is the original four-condition mapping and control ablation. The tracking-loss benchmark below is secondary. Both use scripted hand input. No participant cohort, questionnaire results or interviews are available.

## Four-condition reaching ablation

The experiment follows the proposal's distinction between hand-to-robot mapping and smoothing/control. OmniH2O and HumanPlus motivate RGB-based teleoperation and retargeting between different embodiments. [OmniH2O](https://proceedings.mlr.press/v270/he25b.html) · [HumanPlus](https://proceedings.mlr.press/v270/fu25a.html)

All controllers share neutral calibration, anatomical routing, the input convention, damped position IK, joint and actuator bounds, and the same MuJoCo servos. For signed hand displacement **u** = (mirrored X displacement, negative log-palm-scale displacement, negative image Y displacement), the fixed baseline adds **0.55u** to the neutral gripper target. The improved mapping applies gains **(0.55, 0.28, 0.55)**, clips displacement to **±(0.09, 0.12, 0.09) m**, and clips the resulting goal to the live workspace. The workspace is X −0.32 to −0.08 m for the left arm or 0.08 to 0.32 m for the right, Y −0.20 to 0.16 m, and Z 0.16 to 0.46 m. The basic mapping uses no task-space clipping.

| Condition | Mapping | Optional control improvements |
| --- | --- | --- |
| C1 | Fixed equal gain | Off |
| C2 | Axis-specific gains and workspace clipping | Off |
| C3 | Fixed equal gain | On |
| C4 | Axis-specific gains and workspace clipping | On |

Control improvements apply a Cartesian low-pass filter with a 0.12 s time constant before IK and limit the resulting joint command change to 1 rad/s per joint. With both off, the goal goes directly to IK and the bounded result goes directly to the servos. C4 is the default in the live demo. All runs use continuous valid hand samples and the same constant open-gripper input.

### Procedure

The 96 runs cross four controllers, three layouts (left, right, both), four tasks (vertical, diagonal, depth, workspace edge), and two input profiles (clean and noisy). Target offsets and hand-feature endpoints are specified separately in the benchmark. The right-side task mirrors the lateral component. Each matched group receives identical hand samples. The five-second traces use a 0.8 s ramp at 30 Hz followed by a hold. The noisy profile adds seeded Gaussian noise throughout the trace, with standard deviations of 0.008, 0.018, and 0.008 in signed feature units. The seed is 485, reused for matched controller runs. The traces bypass MediaPipe and are evaluated in simulation time.

- **Success** requires every active site to be within 50 mm for one continuous second. The window is shared in bilateral trials.
- **Final error** is the largest target error among active sites at five seconds, including failed trials.
- **Jitter** is RMS site displacement around its own mean over the final two seconds. For bilateral trials take the larger RMS.
- **Response delay** is time from scripted motion onset to the first sample showing 5 mm of projected motion toward the target. For bilateral trials take the later of the two crossings. Sampling resolution is 33.3 ms.

### Results

Error, jitter, and delay are medians across the 12 tasks in each row.

| Input | Condition | Success | Final error (mm) | Hold jitter (mm RMS) | Response delay (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | C1 | 9/12 | 33.58 | 0.126 | 133 |
| Clean | C2 | 12/12 | 7.17 | 0.123 | 150 |
| Clean | C3 | 9/12 | 33.07 | 0.146 | 200 |
| Clean | C4 | 12/12 | 6.93 | 0.139 | 233 |
| Noisy | C1 | 9/12 | 35.34 | 3.963 | 133 |
| Noisy | C2 | 12/12 | 6.73 | 2.425 | 133 |
| Noisy | C3 | 9/12 | 34.02 | 2.502 | 200 |
| Noisy | C4 | 12/12 | 7.02 | 1.460 | 217 |

All fixed-gain failures were on the workspace-edge task. The improved mapping lowered final error and reached more targets with either control setting. With injected noise, the control bundle reduced median jitter in both mappings and added about 67–83 ms of median response delay. Success coverage stayed the same when toggling controls within either mapping. Clean jitter was below 0.15 mm in all conditions, with slightly higher medians when the bundle was on.

The results characterize these scripted targets and input profiles. They estimate the effect of each bundle together. They do not isolate scaling from workspace clipping or smoothing from rate limiting, measure webcam latency, or establish operator usability.

Reproduce the [ablation data](evidence/aloha_ablation_results.csv) with:

```powershell
python aloha_engineering_benchmark.py --ablation evidence/aloha_ablation_rerun.csv
```

## Secondary tracking-loss benchmark

- **Controllability.** Can the simulated ALOHA reach fixed targets through the existing controller when given known hand inputs?
- **Coordination.** Can the controller bring both grippers into their target regions simultaneously under the same scripted input schedule?
- **Reliability.** What happens to actual gripper movement and command recovery when the input disappears during a reach?

The operator's earlier live session qualitatively confirmed that the integrated webcam drove the matching left and right arms. The controlled experiment below starts at the controller's hand-input interface. It does not measure webcam detection accuracy or human usability. Bimanual outcomes address controller capacity, while human coordination workload remains open.

## Method

Run three target pairs in each of three configurations (left only, right only, both). Repeat the nine configurations under continuous input, a three-frame interruption and a 15-frame interruption. At 30 control updates/s, those interruptions correspond to 100 and 500 ms. An interruption starts in the first quarter-second of the approach and affects the first active hand. The remaining hand's input continues in bilateral runs. Each run begins at the settled neutral pose, uses the same input ramp, and logs five simulated seconds. Recalibration is omitted during the benchmark so automatic reacquisition can be observed.

Success requires the relevant gripper sites to stay within 50 mm of their targets for one continuous second. The bilateral criterion is simultaneous. Final error for each run is the largest terminal error among its active grippers. Peak displacement during loss is measured at the affected gripper relative to its last pre-loss pose. Every row identifies scripted input as its source.

| Input condition | Reaches meeting criterion | Median final error | Maximum affected-site movement during loss | Automatic command resumption |
| --- | ---: | ---: | ---: | ---: |
| Continuous | 9/9 | 17.58 mm | — | — |
| 100 ms interruption | 9/9 | 28.11 mm | 3.60 mm | 9/9 |
| 500 ms interruption | 0/9 | 73.96 mm | 4.80 mm | 0/9 |

Brief loss allowed command updates to resume but increased terminal error in this benchmark. Extended loss suspended updates for the affected arm, consistent with the controller requiring recalibration after longer interruptions. The measured motion during loss includes the robot settling toward its last command. The five-second observation window intentionally contains no recalibration, so the failures do not estimate recovery when the operator presses C.

These are deterministic configurations and their counts describe coverage of the benchmark. They do not estimate a population success rate. Live tracking loss, different motion speeds, operator learning, physical grasping and usability were outside the measured scope.

Reproduce the runs with:

```powershell
python aloha_engineering_benchmark.py evidence/aloha_engineering_rerun.csv
```

Use the measured engineering outcomes in the results section, alongside the qualitative integrated-webcam feasibility check. The methods section can explain how published teleoperation studies motivated common initial conditions, target definitions, and separate single-arm and simultaneous trials.
