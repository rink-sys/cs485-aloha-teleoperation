# Webcam teleoperation of a simulated ALOHA robot

A CS 485 Physical AI project that converts two hands tracked by a webcam into commands for the ALOHA dual-arm robot in MuJoCo. The project also evaluates how hand-to-robot mapping, filtering, and rate limits affect reaching accuracy, hold jitter, and motion-onset delay under scripted inputs.

![ALOHA in the MuJoCo workspace](evidence/aloha_baseline.png)

**Start here** for the setup, demo, and reproduction commands. See the [original evaluation](ALOHA_ENGINEERING_EVALUATION.md) and the [revised fairness evaluation](ALOHA_FAIRNESS_EVALUATION.md) for methods and detailed results. The [four-controller replay](evidence/aloha_ablation_replay.mp4) shows a single matched scripted task. The [revised results figure](evidence/aloha_fairness_figure.png) summarizes the follow-up experiment.

## What we found

The [4K matched-intention replay](evidence/aloha_matched_intention_replay.mp4) compares C1 and C2 on a scripted bilateral workspace-edge task. With identical hand input the fixed-gain baseline misses. When the hand inputs are calculated for the same robot target, both controllers reach it.

- The original 96-run ablation reused the same hand trajectories. Different mappings turned the same input into different intended robot goals, so the accuracy advantage depended partly on the selected input-to-target pairs.
- The 2,684-run follow-up also tested **matched intention**. With standard synthetic noise on the three common targets, every controller passed **90/90** reaches at the 25 mm tolerance. Median final errors were about **17 mm**.
- In those matched runs, adding smoothing and rate limiting to the improved mapping changed median hold jitter from **2.76 to 1.62 mm** and median simulated motion onset from **167 to 233 ms**. The component tests linked most of the hold-jitter reduction on those ramps to filtering.
- Workspace limits bounded motion. They also prevented the improved mapping from reaching the beyond-limit stress target. The raw trials and both evaluations keep those cases visible.

The live webcam demonstration and the scripted benchmarks are separate. Benchmarks measure MuJoCo behavior after the hand input stage. They do not establish human usability, camera-to-robot latency, or physical grasping performance.

## Setup

The verified setup is Windows with Python 3.14.3. The dependencies are pinned in [requirements.txt](requirements.txt). Use a dedicated virtual environment. The commands below run from the repository root and call the environment's Python directly, so PowerShell activation policy does not matter.

```powershell
python --version  # Use Python 3.14.3 for the verified environment.
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe --fail --location https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task --output hand_landmarker.task
Get-FileHash hand_landmarker.task -Algorithm SHA256
```

The expected SHA-256 is `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. Put `hand_landmarker.task` beside `aloha_live_hands.py`. The model is downloaded from Google MediaPipe rather than committed. MuJoCo Menagerie downloads the ALOHA asset on first use if it is absent from its cache. The numerical benchmarks bypass the hand model and webcam, so the `.task` download is required only for landmark inference and the controller smoke check.

On Unix-like systems, create the environment with `python3.14 -m venv .venv` and use `.venv/bin/python` in place of the Windows executable. Use `curl` in place of `curl.exe`. Simulator rendering and camera behavior were verified on Windows.

## Run the live demo

```powershell
.\.venv\Scripts\python.exe aloha_live_hands.py
```

OpenCV uses DirectShow camera 0 on Windows. The verified webcam was the built-in camera. Put the mirrored webcam window and MuJoCo viewer side by side. Before calibrating, confirm that your anatomical left hand has the **Left** label. Keep your palms visible and start with small movements.

| Key | Action in the webcam window |
| --- | --- |
| **C** | Start a three-second countdown. Raise both palms and wait for calibration. |
| **P** | Pause or resume. Press **C** after resuming. |
| **R** | Reset ALOHA to its settled neutral pose. |
| **Q** or **Esc** | Exit. |

Move one hand at a time to check its arm, then move both. Pinch thumb and index finger to close the matching gripper and release the pinch to reopen it. Keep palm orientation stable when moving forward and back. Apparent palm size is a depth cue that changes with orientation. The affected arm holds the previous command during loss. If tracking is absent for too long, reacquire both palms and press **C**.

| Symptom | What to check |
| --- | --- |
| Feed shows an OBS logo or blank video | Exit and try the built-in webcam index. The verified device is `--camera 0`. The index is machine-specific. |
| Camera fails to open | Verify your device in the operating system's Camera app, close other camera apps, and check camera permissions. Use `--tracking-only` to isolate webcam capture and landmark detection. |
| Hand labels are reversed | Restart with `--no-swap-hands` and check the labeled overlay again. |
| Both labels appear but the arms hold still | Focus the webcam window, press **C**, and keep both palms visible through the countdown. |
| First launch cannot load ALOHA | Allow Menagerie to acquire the official asset, then retry. |
| The viewer cannot start on a headless machine | Use the camera-free benchmark commands below. |

For optional local metrics, create `runs` and run with `--log runs/demo.csv`. Use a fresh filename because the app protects existing CSVs. `--duration 15` ends capture after roughly 15 seconds. `--objects` loads the original experimental props. `--study` provides an optional fixed-target operator mode described in the [archived operator protocol](archive/ALOHA_STUDY_PROTOCOL.md).

### Grasp a cube

```powershell
.\.venv\Scripts\python.exe aloha_live_hands.py --grasp
```

The orange cube starts on a narrow stand near the left gripper. Calibrate with **C**, then use the left hand with thumb and index spread apart. Move it slightly toward the center of the mirrored image and down until the cube is between the fingertips. Pinch, pause briefly for the fingers to close, then lift slowly. Open your pinch to release and press **R** to reset the cube and arms.

`python aloha_live_hands.py --check --grasp` reproduces a scripted grasp using physical contact with both fingers. The check lifted the cube about 54 mm and released it. This is a separate demo and does not change the reaching study or establish live grasp success.

## Reproduce the results

The first command checks model mappings, startup hold, directional motion, gripper actuation, loss behavior, and Hand Landmarker initialization. The three benchmark commands then reproduce the archived trials with no camera or viewer. The fairness run is substantially longer than the other commands and prints progress. Use fresh paths for every rerun.

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
$python = ".\.venv\Scripts\python.exe"

& $python aloha_live_hands.py --check
& $python aloha_engineering_benchmark.py runs/tracking_loss.csv
& $python aloha_engineering_benchmark.py --ablation runs/original_ablation.csv
& $python aloha_fairness_benchmark.py runs/fairness.csv
& $python aloha_fairness_benchmark.py runs/fairness.csv --analyze --figure runs/fairness.png
```

| Run | Expected rows | Published references |
| --- | ---: | --- |
| Tracking loss, C4 only | 27 | [CSV](evidence/aloha_engineering_results.csv), [evaluation](ALOHA_ENGINEERING_EVALUATION.md#secondary-tracking-loss-benchmark) |
| Original C1–C4 ablation | 96 | [CSV](evidence/aloha_ablation_results.csv), [figure](evidence/aloha_ablation_chart.png) |
| Fairness follow-up | 2,684 | [CSV](evidence/aloha_fairness_results.csv), [figure](evidence/aloha_fairness_figure.png), [audit](ALOHA_FAIRNESS_EVALUATION.md) |

The fairness analyzer checks that all four controllers appear in every matched primary group, verifies that common matched goals are within the nominal mapping, and rejects inconsistent tolerance outcomes. It prints task-level summaries, paired differences, seed ranges, and component results. For example, analyzing the committed CSV runs the reporting stage without rerunning simulation:

```powershell
& $python aloha_fairness_benchmark.py evidence/aloha_fairness_results.csv --analyze --figure runs/report_from_committed_data.png
```

For an exact comparison on the verified setup, compare file hashes. If the results differ on another platform or dependency stack, compare the row keys, status flags and geometry first, then report numerical differences instead of replacing the committed reference files.

```powershell
Get-FileHash runs/original_ablation.csv, evidence/aloha_ablation_results.csv
Get-FileHash runs/fairness.csv, evidence/aloha_fairness_results.csv
```

## How the system and experiments work

```text
Webcam -> OpenCV -> MediaPipe -> signed displacement from neutral
  -> Cartesian gripper goal -> damped position IK
  -> bounded joint targets -> MuJoCo position servos -> measured gripper site
```

Tracking assigns landmarks by handedness, and calibration records a neutral palm position for each side. Horizontal movement and vertical movement come from the image. Change in apparent palm size supplies the depth cue. A two-threshold pinch gesture toggles the corresponding gripper. The arms share the camera and physics scene while receiving separate goals.

| Condition | Mapping | Extra controls |
| --- | --- | --- |
| C1 | Fixed gain of 0.55 on every signed feature | Off |
| C2 | Axis gains 0.55 / 0.28 / 0.55, relative clipping and world workspace limits | Off |
| C3 | Same fixed mapping as C1 | Cartesian smoothing and joint-command rate limiting |
| C4 | Same improved mapping as C2 | Cartesian smoothing and joint-command rate limiting |

All conditions share calibration, damped IK, joint and actuator bounds, and the same robot model. The optional controls use a 0.12 s Cartesian filter and a 1 rad/s joint-command rate limit. The tested live interface defaults to C4.

In the scripted experiments Python specifies hand-feature endpoints and a ramp followed by a hold. A seed selects a reproducible synthetic noise sequence. MuJoCo computes the robot trajectory, and the benchmark reads the named gripper sites after stepping. **Identical input** asks what each controller does with the same input. **Matched intention** analytically chooses an endpoint for each mapping to target the same world point before simulation, retaining any clipping. The common targets and stress targets are reported separately.

Final error is distance from the measured gripper site to the target at five seconds. Jitter is RMS gripper position variation around its own mean during the final two seconds. Onset is a sampled displacement threshold toward the target. Success requires one second inside the specified radius, simultaneously for both active arms. See the [fairness evaluation](ALOHA_FAIRNESS_EVALUATION.md) for exact perturbation levels, seeds, timing, thresholds, and interpretation.

## Teammate handoff

| Location | Purpose |
| --- | --- |
| [aloha_live_hands.py](aloha_live_hands.py) | Camera, landmark assignment, calibration, IK, controller and live viewer |
| [aloha_pilot_check.py](aloha_pilot_check.py) | Camera-free controller and model verification |
| [aloha_engineering_benchmark.py](aloha_engineering_benchmark.py) | Original ablation and separate C4 tracking-loss experiments |
| [aloha_fairness_benchmark.py](aloha_fairness_benchmark.py) | Revised matched protocols, sensitivity analysis, components and report figure |
| [aloha_reach_study.py](aloha_reach_study.py) | Optional experiment mode for recorded operator reaching |
| [evidence/](evidence/) | Reference results, charts and simulation replays |
| [archive/](archive/) | Earlier prototypes, related-work notes, and unused human-study materials |

1. Run the controller check before modifying the system and keep a known-good C4 reference run.
2. When testing a controller change, use a branch and keep the mapping and control switches independent. Keep input traces, seeds and targets matched between controllers.
3. Write new trial outputs to `runs/`. Record what changed and the command, dependency versions, and study parameters needed to reproduce the result. Update the interpretation together with any new reference dataset.
4. If continuing the study, first validate MediaPipe noise and camera-to-motion timing with synchronized live data. If doing human trials, use the operator protocol and report those data separately from scripted runs. Do not commit identifying recordings or responses.
5. For a grasping follow-up, define success using the object's measured pose and physical contact, lift, and release. A gripper-close command alone does not establish a successful grasp.

## Credits

The robot scene comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha), the simulator is [MuJoCo](https://github.com/google-deepmind/mujoco), and hand landmarks come from [Google MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker). Related-work foundations are [OmniH2O](https://proceedings.mlr.press/v270/he25b.html) and [HumanPlus](https://proceedings.mlr.press/v270/fu25a.html). Third-party assets and dependencies retain their upstream terms.
