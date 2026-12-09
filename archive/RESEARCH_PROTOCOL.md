# CS 485 pilot research protocol

## Research question and scope

Can one operator use an ordinary webcam to command the two arms and grippers of a simulated ALOHA robot independently and simultaneously? This pilot measures feasibility for one operator and one setup. It also records failures that would guide a larger evaluation.

The operator confirmed that the integrated webcam drove the matching left and right arms after calibration and a handedness correction. This is a qualitative live result. No quantitative operator trial log accompanied that confirmation. The prior capture-rate CSV used OBS and measures app throughput with that virtual feed. The synthetic controller check establishes motion, gripper travel and settle behavior under known inputs. Use it as the simulation baseline.

## Run a recorded session

1. Put the laptop on a fixed surface and keep lighting and camera distance consistent. Record the setup and any camera or handedness overrides. Open PowerShell in the project folder and run `python aloha_live_hands.py --log operator01.csv`.
2. Rehearse both arms and pinches before recording scored trials. Each trial begins with **M** in the webcam window. Use the three-second countdown to bring your hands back to the required starting position. At **TRIAL ACTIVE**, do the indicated movement immediately and then hold the ending pose. Each trial closes automatically after 12 seconds.
3. Before each trial, restore the required starting pose and let the robot settle. Recalibrate with **C** when necessary, outside the timed interval. Begin relaxed with both labels visible. If a trial fails, keep the log and note what happened. Record any practice or interruptions separately.
4. For a short pilot, perform each trial below once in order. For the repeatable evaluation, perform five blocks of this sequence. Use one fresh CSV per block. For each block, use this command with its log and a fresh output path:

```powershell
python aloha_analyze_trials.py operator01.csv --trials hold left_up right_up bilateral left_close left_open right_close right_open left_occlude right_occlude --output operator01_report.json
```

| Trial | Starting pose and movement at **TRIAL ACTIVE** | Scored outcome |
| --- | --- | --- |
| `hold` | Both palms still for ten seconds | Each hand detected in at least 95% of frames. Both gripper sites stay within 5 mm of baseline. |
| `left_up` | Both hands near neutral. Raise the left hand only. | Left site moves up 20 mm within two seconds. Right site stays within 5 mm of baseline during that window. |
| `right_up` | Return to neutral. Raise the right hand only. | Same criteria with sides reversed. |
| `bilateral` | Return to neutral. Raise the left hand and lower the right. | Both sites reach 20 mm in their respective directions within the same two-second window. |
| `left_close` | Both grippers open and stable. Pinch only the left hand. | Left summed finger travel decreases by at least 40 mm within two seconds. Right changes by at most 5 mm. |
| `left_open` | Left held pinched. Release only the left pinch. | Left summed finger travel increases by at least 40 mm within two seconds. Right changes by at most 5 mm. |
| `right_close`, `right_open` | Repeat pinch and release on the right. | Same criteria with sides reversed. |
| `left_occlude`, `right_occlude` | Keep the other hand visible and stationary. Hide the tested hand for about one second. | Tested hand is missing for at least 0.75 s in the first two seconds, receives no active updates during those missing frames and stays within 5 mm of baseline. Other hand remains detected in at least 90% of frames. Recalibrate between these trials. |

The scorer reports pass counts, per-hand and simultaneous detection fractions, active command update rates, peak site drift, and session processing percentiles. It also estimates target-to-motion time during the directional trials from two 10 mm threshold crossings. Report this as **controller response**. A side-by-side screen recording can establish an approximate camera-to-visible-motion delay by counting frames from gesture onset to visible robot response. Log trial outcomes with the number of valid, failed and interrupted trials. A scored failure is data.

## Evidence and remaining research

| Question | Evidence currently available | Remaining measurement |
| --- | --- | --- |
| Can the simulator hold its initial pose? | Both gripper sites drifted 0.666 mm in two seconds after settling in the camera-free check. | Repeat the hold while live tracking drives the controller. |
| Can each side respond independently and can both move simultaneously? | Six synthetic directional trials passed. Bilateral synthetic Z displacement was +40.29 mm left and −41.54 mm right. The operator confirmed that the live side assignment now works. | Score the recorded unilateral and bilateral trials. |
| Do pinches drive the corresponding gripper? | Both simulated grippers changed from 74.00 to 16.49 mm summed finger travel under synthetic input. | Measure live close and release success for each hand. |
| How does the system handle tracking loss? | Synthetic loss held the commanded pose with 0.379 mm of measured site drift per arm over two seconds. | Score live occlusion and note recovery or recalibration time from the recording. |
| Can the operator reach or grasp an object? | The original cube and bar can be loaded in experimental mode. | After completing the baseline trials, record reach-only attempts separately. Treat grasping as unverified until measured. |

Files supporting this protocol are the live runner `aloha_live_hands.py`, camera-free verification `aloha_pilot_check.py`, analyzer `aloha_analyze_trials.py`, controller check log and demonstration recordings. Keep raw operator CSVs alongside generated reports.
