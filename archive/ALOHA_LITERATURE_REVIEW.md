# Literature review and evaluation rationale

## Drăgoi et al. (2026)

*Interactive Teleoperation of an Articulated Robotic Arm Using Vision-Based Human Hand Tracking*. Biomimetics 11(2), 151. DOI 10.3390/biomimetics11020151.

Section 2.4.6 describes 42 self-identified students, anonymous IDs, one practice run, and one scored physical pick-and-place trial with up to three attempts. The study reports success, termination time, attempts, planar final placement error for successful trials, and one five-point ease-of-use item. Group analysis is descriptive and uses one measured trial per person. The study used one controller and one object in a planar setup. Its success definition rests on release in a target area. We use standardized initial states, practice and explicit endpoint definitions, and retain final error from timeouts. Its object placement error does not validate our three-dimensional gripper tolerance. [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12938618/)

## Girbés-Juan et al. (2022)

*Combining Haptics and Inertial Motion Capture to Enhance Remote Control of a Dual-Arm Robot*. Journal on Multimodal User Interfaces 16, 219–238. DOI 10.1007/s12193-021-00386-8.

Section 6 reports 22 operators, mostly undergraduate and PhD students and largely inexperienced in the relevant technologies. Operators received instruction and practiced before counterbalanced trials capped at 150 s. The evaluation isolated left-arm placement of a whiteboard and right-arm wiping. The left task used inertial motion capture. The right task compared inertial input and haptics. It evaluated final pose error for placement and time, kinematics, force/torque and wiping outcomes for the respective tasks. Pre/post questionnaires covered background and impressions. The results include a one-way ANOVA for wiping time. Their isolated tasks have different demands and the setup excluded left-handed operators. We use separate single-arm trials, matched spatial targets, a cap and a simultaneous condition that directly tests coordination. [Full text](https://link.springer.com/article/10.1007/s12193-021-00386-8)

## Pérez-D’Arpino, Khurshid and Shah (2024)

*Experimental Assessment of Human–Robot Teaming for Multi-step Remote Manipulation with Expert Operators*. ACM Transactions on Human-Robot Interaction 13(3). DOI 10.1145/3618258.

The MIT repository abstract reports 12 expert operators in a within-subject study comparing imitation-based direct teleoperation with 2D and 3D perception, teleautonomy, and teleautonomy with assisted planning. The authors report task times, re-grasps, collisions, TLX workload, and expertise-by-interface effects. The repository and ACM full-text endpoints were inaccessible during review. Recruitment details, questionnaire administration, exact task steps, and model specification remain unverified here. The transferable principle is to define task-level outcomes before data collection and preserve each operator's repeated measures. Contact metrics become meaningful if we later evaluate a physical cube transfer in simulation. [MIT repository and abstract](https://dspace.mit.edu/entities/publication/e057a3da-5ad7-435d-bfef-9dcbef3c2eb0)

## Vidyadharan et al. (2026)

*Hands, Keys, or Joysticks: Comparing Control Interfaces for Tangible Social Interactions in Remote Presence Robots*. International Journal of Social Robotics 18, article 112. DOI 10.1007/s12369-026-01451-6.

Sections 4–6 describe 30 unpaid volunteers in a counterbalanced within-participant comparison of gesture, keyboard and joystick control of Quori. Participants trained before performing scripted social actions with a prerecorded partner. The authors recorded interaction times and deviations, administered NASA-TLX, SUS, UEQ and individual rating items after each condition, and conducted structured interviews. They used repeated-measures ANOVA for time and rating outcomes and Cochran’s Q tests for action deviations. Their technically experienced sample and discrete social gestures differ from continuous ALOHA reaching. We transfer standardized instruction, counterbalancing and a structured debrief. Our custom items receive item-level descriptive summaries. [Full text](https://link.springer.com/article/10.1007/s12369-026-01451-6)

## Implementation decisions

The prior logs recorded sampled site coordinates, detection flags, controller activity, frame timing, pinch ratios and finger travel. They lacked fixed environment targets, trial identifiers for a formal study and an automatic pose-based success measure. The study reads named gripper sites through MuJoCo's `data.site_xpos` after physics stepping. It adds noncontact targets, a shared dwell for dual-arm success, trial timing and identifiers, and condition-level summaries derived from participant-level records. The protocol defines a matched-target feasibility study, with initial tolerance and time limit documented as design choices.
