# ALOHA target-reaching study

## Questions and design

- **RQ1 Controllability.** Measure left and right target reaching using actual MuJoCo gripper sites in world coordinates.
- **RQ2 Bimanual coordination.** Compare each participant's single-arm and simultaneous trials. The same three target pairs recur across conditions. Use same-side error and tracking measures for the cleanest comparisons. Dual completion time includes waiting for both arms and reflects different task demands.
- **RQ3 Usability and limitations.** Link tracking gaps, position traces and observer notes to item-level ratings and interview themes.

Recruit 4–8 available volunteers for an exploratory feasibility study. Confirm the course's participant-study process with the instructor before recruitment. Assign IDs such as P01 and archive only pseudonymous research data. Keep any ID key and permission records outside the research dataset. Standardize the laptop, camera, framing, lighting, two-window layout, and controller version. Record deviations in the session notes.

The evaluated interface is the current webcam controller. Single and dual operation compare task demands within that interface. An earlier controller would require separate validation before it could support a fair comparison. Keep the optional physics-based cube transfer outside the primary experiment until successful physical contact, lift, transport, and placement can be verified.

## Procedure

1. Give everyone the same verbal description and a one-minute demonstration. Explain that the center of the marked gripper site should enter the corresponding colored sphere and remain there. For bilateral trials both sites must stay inside their own spheres together. Keep both palms visible even when one robot arm is inactive.
2. Allow three minutes of practice, including at least one attempted reach in each condition if time allows. Run practice with the command below and exit after the practice interval. Record actual practice exposure.
3. Start the measured session in a fresh output directory. Assign condition orders 1–6 in sequence across participants, then cycle if recruiting more than six. The orders are LRB, LBR, RLB, RBL, BLR, BRL, where B means both. With fewer than six participants use the first available orders and report their distribution.
4. The researcher presses **N** for each of nine trials. Each starts from the settled neutral pose after a three-second countdown and visibility of both hands. Ask the participant to keep their hands comfortably still until GO. Only the designated arms receive new commands. The trial ends at automatic success or the 20-second limit; **R** aborts an active trial and **Q** exits. Finish all nine scheduled trials and record interruptions or departures from protocol.
5. After the reaches, run the tracking-loss diagnostic and administer the six-item questionnaire and brief interview. Leave skipped questionnaire items blank and explain why if known.

```powershell
python aloha_live_hands.py --study data/P01_practice --participant P01 --order 1 --practice
python aloha_live_hands.py --study data/P01 --participant P01 --order 1
python -m archive.aloha_reach_analysis data/P01 data/P02 --out data/analysis
```

Give participants the same verbal cues and avoid coaching during scored trials. If completing fewer than two participants, pass only the session folders that exist. The analysis plot requires matplotlib. Operator frames and images are not stored by study mode.

## Target geometry and scoring

Targets are anchored to the settled gripper locations. Three offsets in metres are (0, 0, +0.075), (+0.025, −0.025, +0.075), and (−0.025, +0.025, +0.075) for the left arm, with X mirrored for the right. Spheres are visual and have no contact forces. The start distance is 75–83 mm. The 50 mm tolerance therefore requires at least 25–33 mm of movement from neutral. This is a deliberately forgiving initial feasibility threshold. The camera-free controller replay reached all nine configurations, with terminal active-site errors of about 18–20 mm. This verifies reachability at that threshold, without estimating difficulty for operators. Freeze task parameters before collecting measured data.

A success requires Euclidean error at or below 50 mm for one continuous second in sampled time. A sample gap greater than 150 ms breaks dwell. For dual trials the dwell interval is shared. The control mapping stays calibrated until loss invalidates the original calibration; this is counted as part of the interface's behavior during the timed reach. Timestamp fields include UTC start and end and monotonic sample clocks. Completion time includes the dwell. Aborts and unfinished sessions are reported separately from scored timeouts. Tracking availability is calculated from processed frames; sample gaps are reported separately.

The analysis includes final and median error, path length and overshoot projected onto the initial-to-target direction. In unilateral trials use the inactive side's peak motion as a cross-arm interference diagnostic. Distinguish seeing tracking loss during a timeout from proving that it caused the timeout. Use observer notes for unexpected motion, loss of calibration, confusion about direction, or software interruptions.

## Tracking-loss diagnostic

Use the existing webcam mode with a separate CSV log. Press **M** after calibration, wait for TRIAL ACTIVE, then hide the designated hand for about one second while holding the other hand still. Show the hidden hand again and hold it still. Observe whether commands resume. After the trial timer ends, press **C** and follow the countdown. Repeat on the other side. Use a separate log per side.

```powershell
python aloha_live_hands.py --log data/P01_loss_left.csv
python archive/aloha_analyze_trials.py data/P01_loss_left.csv --trials left_occlude
```

Use the detection flag transitions to time the observed occlusion, site positions to quantify peak displacement from the last pre-loss sample, and the first active-update frame after reacquisition to determine recovery time. If updates resume only after C, record reacquisition and re-engagement separately. The basic diagnostic scorer reports disappearance and hold behavior over its two-second scoring window. Measure re-engagement from the full log and annotate visible unexpected motion. Do not claim physical safety from this simulated task.

## Analysis and evidence

Use the participant as the unit of interpretation. The analyzer returns participant-by-condition summaries and within-person dual-minus-single differences. Report denominators for success and successful-only times, plus terminal errors for both successes and timeouts. Include abort counts and missing data. Use plots linking each participant across conditions and describe patterns and exceptions. With this convenience sample, restrict claims to exploratory estimates. For questionnaire items report response counts and medians individually. Summarize themes with counts of distinct participants and de-identified examples when permission allows.

Evidence available today includes a qualitative live mapping confirmation, synthetic physics/controller checks, and OBS throughput from the earlier virtual-camera run. Timed target-reaching trials with operators, questionnaire responses, interview themes, and cube transfer outcomes remain uncollected. Synthetic verification data never enter the study analysis.

The regular demo, pre-study logs, and original evaluation materials remain available. This protocol supersedes their movement-only thresholds for the new fixed-target study.
