# ALOHA research summary

No participant cohort is available. The active research scope and measured results are in the [engineering evaluation](ALOHA_ENGINEERING_EVALUATION.md).

| Evidence | Status | Claim supported |
| --- | --- | --- |
| Earlier controller checks | Recorded in aloha_controller_check.log. The stock ALOHA gripper sites drifted 0.666 mm per arm after settling, over two simulated seconds. | The simulation has a stable starting pose under its position servos. |
| Live feasibility check | The operator confirmed the integrated webcam drove each matching arm after the handedness correction. | The webcam-to-robot loop worked for that live setup. |
| Fixed-target study verification | All nine target configurations scored success under scripted hand inputs through the same physics controller. Terminal active-site error was approximately 18–20 mm. Dwell, sparse samples, timeout and abort handling were checked. | The chosen target offsets are reachable by the controller and the scoring workflow can record outcomes. |
| Participant trials | No scored human-operated fixed-target CSVs have been collected. | Human reaching success, timing, error, tracking reliability, and differences in simultaneous control are open. |
| Questionnaire and interviews | Instrument and coding sheet prepared. No responses collected. | Usability, predictability, and operator-reported causes of difficulty are open. |
| Object interaction | Existing experimental cube and bar are available in the demo. | Physical transfer and grasping efficacy remain unverified. |

The target task treats end-effector position as the outcome. It omits orientation, object handling, precision contact, and force feedback. The simultaneous condition requires more than one target, so compare same-side errors and tracking as well as joint completion time. The 50 mm tolerance is a pilot design choice. A small convenience sample on one webcam setup supports feasibility estimates and failure discovery. It cannot establish effectiveness across operators, environments, hardware, or competing interfaces.

For the final presentation, show the perception-to-actuation pipeline and explain the matched-target conditions. Report observed performance with the number of participants and eligible trials. Present coded operator evidence alongside task metrics when collected. Use the synthetic results to justify task reachability and the scoring implementation.
