"""Webcam teleoperation for the MuJoCo Menagerie ALOHA scene."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import sys
import time
import re

import cv2
import mediapipe as mp
import mujoco
import mujoco.viewer
import mujoco_menagerie as mm
import numpy as np


SIDES = ("Left", "Right")
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
COLORS = {"Left": (80, 240, 80), "Right": (255, 170, 40)}
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
HAND_MODEL = Path(__file__).with_name("hand_landmarker.task")
WINDOW = "Webcam | ALOHA teleoperation"
ARM_RATE = 1.0  # rad/s
GRIP_RATE = 0.10  # m/s of driven finger travel
TRACKING_GRACE = 0.25  # seconds before explicit recalibration is required


def named_id(model, kind, name):
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"ALOHA model is missing {name} ({kind.name})")
    return index


class Arm:
    def __init__(self, model, side):
        prefix = side.lower() + "/"
        names = [prefix + joint for joint in JOINTS]
        self.joints = np.array([named_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
        self.actuators = np.array([named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names])
        self.gripper = named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + "gripper")
        self.site = named_id(model, mujoco.mjtObj.mjOBJ_SITE, prefix + "gripper")
        finger = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + "left_finger")
        other_finger = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + "right_finger")
        self.finger_qpos = model.jnt_qposadr[[finger, other_finger]]
        self.qpos = model.jnt_qposadr[self.joints]
        self.dof = model.jnt_dofadr[self.joints]
        actuators = np.r_[self.actuators, self.gripper]
        if (
            not np.array_equal(model.actuator_trnid[actuators, 0], np.r_[self.joints, finger])
            or not np.all(model.actuator_trntype[actuators] == mujoco.mjtTrn.mjTRN_JOINT)
            or not np.allclose(model.actuator_gear[actuators, 0], 1)
            or not np.all(model.actuator_ctrllimited[actuators])
            or not np.all(model.jnt_limited[self.joints])
        ):
            raise ValueError(f"Unexpected actuator mapping or limits for {side}")
        ctrl_low, ctrl_high = model.actuator_ctrlrange[self.actuators].T
        joint_low, joint_high = model.jnt_range[self.joints].T
        self.low = np.maximum(ctrl_low, joint_low)
        self.high = np.minimum(ctrl_high, joint_high)
        self.grip_low, self.grip_high = model.actuator_ctrlrange[self.gripper]
        self.clear_calibration()

    def clear_calibration(self):
        self.origin = None
        self.target = None
        self.previous_hand = None
        self.missing_for = 0.0
        self.closed = False


class Teleoperation:
    def __init__(self, objects=False, *, grasp=False):
        spec = mm.get("aloha").spec()
        if grasp:
            # The tabletop is below the hand-motion envelope. Put a narrow
            # stand under the cube so the fingers can close around its sides.
            center = [-0.148, -0.019]
            top = 0.255
            spec.worldbody.add_geom(
                name="grasp_stand", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[*center, top / 2], size=[0.011, 0.010, top / 2],
                rgba=[0.28, 0.52, 0.65, 1],
            )
            cube = spec.worldbody.add_body(name="grasp_cube", pos=[*center, top + 0.0155])
            cube.add_freejoint()
            cube.add_geom(
                name="grasp_cube", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.015] * 3, rgba=[1, 0.35, 0.04, 1], density=250,
                friction=[1.3, 0.005, 0.0001], condim=4,
            )
        if objects:
            # Retain the original pilot props as a separate, experimental mode.
            for name, pos, size, color, density in (
                ("target_cube", [0.23, 0.14, 0.0355], [0.035] * 3, [0.95, 0.25, 0.08, 1], 350),
                ("bimanual_bar", [0, 0.18, 0.0255], [0.15, 0.025, 0.025], [0.95, 0.72, 0.10, 1], 250),
            ):
                body = spec.worldbody.add_body(name=name, pos=pos)
                body.add_freejoint()
                body.add_geom(name=name + "_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=size, rgba=color, density=density,
                              friction=[1.2, 0.005, 0.0001], condim=4)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.key = named_id(self.model, mujoco.mjtObj.mjOBJ_KEY, "neutral_pose")
        self.arms = {side: Arm(self.model, side) for side in SIDES}
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        mujoco.mj_forward(self.model, self.data)
        # Let the stock position servos settle under gravity before showing the pose.
        mujoco.mj_step(self.model, self.data, nstep=round(2 / self.model.opt.timestep))
        mujoco.mj_forward(self.model, self.data)
        self.step_remainder = 0.0
        self.calibrate({})

    def calibrate(self, hands):
        """Anchor each visible hand to the current commanded pose."""
        self.ik_data.qpos[:] = self.data.qpos
        for arm in self.arms.values():
            self.ik_data.qpos[arm.qpos] = self.data.ctrl[arm.actuators]
        mujoco.mj_kinematics(self.model, self.ik_data)
        for side, arm in self.arms.items():
            arm.clear_calibration()
            if side in hands:
                position, pinch = hands[side]
                arm.origin = position.copy()
                arm.previous_hand = position.copy()
                arm.anchor = self.ik_data.site_xpos[arm.site].copy()
                arm.target = arm.anchor.copy()
                arm.closed = pinch < 0.32

    def solve_ik(self, arm, target):
        """Retain the pilot's damped site Jacobian solve, using position only."""
        work = self.ik_data
        work.qpos[:] = self.data.qpos
        work.qpos[arm.qpos] = self.data.ctrl[arm.actuators]
        jac = np.zeros((3, self.model.nv))
        damping = 0.04 ** 2 * np.eye(3)
        for _ in range(12):
            mujoco.mj_kinematics(self.model, work)
            mujoco.mj_comPos(self.model, work)
            error = target - work.site_xpos[arm.site]
            if np.linalg.norm(error) < 0.001:
                break
            mujoco.mj_jacSite(self.model, work, jac, None, arm.site)
            j = jac[:, arm.dof]
            delta = j.T @ np.linalg.solve(j @ j.T + damping, error)
            delta *= min(1.0, 0.12 / max(np.linalg.norm(delta), 1e-9))
            work.qpos[arm.qpos] = np.clip(work.qpos[arm.qpos] + delta, arm.low, arm.high)
        return work.qpos[arm.qpos]

    @staticmethod
    def mapped_goal(side, anchor, displacement, mapping):
        if mapping == "basic":
            return anchor + 0.55 * displacement
        delta = displacement * [0.55, 0.28, 0.55]
        if mapping == "gains":
            return anchor + delta
        goal = anchor + np.clip(delta, [-0.09, -0.12, -0.09], [0.09, 0.12, 0.09])
        if mapping == "relative":
            return goal
        x_limits = (-0.32, -0.08) if side == "Left" else (0.08, 0.32)
        return np.clip(goal, [x_limits[0], -0.20, 0.16], [x_limits[1], 0.16, 0.46])

    def apply_goal(self, arm, goal, dt, *, smoothing, rate_limiting):
        if smoothing:
            arm.target += (-np.expm1(-dt / 0.12)) * (goal - arm.target)
        else:
            arm.target[:] = goal
        desired = self.solve_ik(arm, arm.target)
        if rate_limiting:
            existing = self.data.ctrl[arm.actuators]
            desired = existing + np.clip(desired - existing, -ARM_RATE * dt, ARM_RATE * dt)
        self.data.ctrl[arm.actuators] = desired

    def update(self, hands, dt, elapsed=None, *, improved_mapping=True, control_improvements=True):
        """Hold during occlusion and rebase small reacquisitions to avoid a jump."""
        active = set()
        for side, arm in self.arms.items():
            if side not in hands:
                arm.missing_for += dt if elapsed is None else elapsed
                if arm.missing_for > TRACKING_GRACE:
                    arm.clear_calibration()
                continue
            if arm.origin is None:
                continue
            position, pinch = hands[side]
            change = position - arm.previous_hand
            if np.linalg.norm(change) > 0.18:
                arm.clear_calibration()
                continue
            if arm.missing_for:
                arm.origin += change
                arm.missing_for = 0.0
            arm.previous_hand = position.copy()
            # Shared axis convention for mirrored x, apparent scale, and image y.
            displacement = (position - arm.origin) * [1, -1, -1]
            goal = self.mapped_goal(side, arm.anchor, displacement, "full" if improved_mapping else "basic")
            self.apply_goal(arm, goal, dt, smoothing=control_improvements,
                            rate_limiting=control_improvements)
            if pinch < 0.32:
                arm.closed = True
            elif pinch > 0.52:
                arm.closed = False
            grip = arm.grip_low if arm.closed else arm.grip_high
            current = self.data.ctrl[arm.gripper]
            self.data.ctrl[arm.gripper] += np.clip(grip - current, -GRIP_RATE * dt, GRIP_RATE * dt)
            active.add(side)
        return active

    def step(self, dt):
        step = self.model.opt.timestep
        elapsed = self.step_remainder + dt
        count = int(elapsed / step)
        self.step_remainder = elapsed - count * step
        if count:
            mujoco.mj_step(self.model, self.data, nstep=count)
            mujoco.mj_forward(self.model, self.data)


def create_landmarker():
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def hand_samples(result, aspect, swap=False):
    """Resolve anatomical labels independently of detection order."""
    hands, landmarks, seen = {}, {}, set()
    for categories, points in zip(result.handedness, result.hand_landmarks):
        if not categories or categories[0].score < 0.65:
            continue
        side = categories[0].category_name
        if side not in SIDES:
            continue
        if swap:
            side = "Right" if side == "Left" else "Left"
        if side in seen:
            hands.pop(side, None)
            landmarks.pop(side, None)
            continue
        seen.add(side)
        xy = np.array([(p.x, p.y / aspect) for p in points])
        palm = 0.5 * (np.linalg.norm(xy[0] - xy[9]) + np.linalg.norm(xy[5] - xy[17]))
        if not np.isfinite(xy).all() or palm < 0.015:
            continue
        center = xy[[0, 5, 9, 13, 17]].mean(axis=0)
        # Palm size is a monocular depth cue and varies with hand rotation.
        position = np.array([center[0], np.log(palm), center[1]])
        hands[side] = (position, np.linalg.norm(xy[4] - xy[8]) / palm)
        landmarks[side] = points
    return hands, landmarks


def draw_overlay(frame, landmarks, robot, paused, calibration_prompt="", study=False):
    height, width = frame.shape[:2]
    for row, side in enumerate(SIDES):
        color = COLORS[side]
        arm = robot.arms[side] if robot else None
        state = "missing"
        if side in landmarks:
            points = [(round(p.x * width), round(p.y * height)) for p in landmarks[side]]
            for start, end in HAND_CONNECTIONS:
                cv2.line(frame, points[start], points[end], color, 2)
            for point in points:
                cv2.circle(frame, point, 3, color, -1)
            cv2.putText(frame, side, points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            state = "tracked"
            if arm:
                state = "press C to calibrate" if arm.origin is None else (
                    "pinched" if arm.closed else "open")
        cv2.putText(frame, f"{side}: {state}", (12, 52 + 24 * row),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    controls = "Q quit" if robot is None else "C calibrate | P pause | R reset | M mark | Q quit"
    if study:
        controls = "N next reach | R abort/reset | Q quit"
    if paused:
        controls = "PAUSED | " + controls
    cv2.putText(frame, controls, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    if calibration_prompt:
        cv2.putText(frame, calibration_prompt, (12, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)


def configure_camera(camera):
    camera.lookat[:] = [0, 0, 0.20]
    camera.distance = 1.55
    camera.azimuth = 90
    camera.elevation = -15


def live(args):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Could not open camera {args.camera}. Check that the physical webcam works "
                "in the Camera app, then close that app before retrying."
            )
        robot = None if args.tracking_only else Teleoperation(args.objects, grasp=args.grasp)
        with ExitStack() as stack:
            landmarker = stack.enter_context(create_landmarker())
            viewer = None
            if robot:
                viewer = stack.enter_context(mujoco.viewer.launch_passive(
                    robot.model, robot.data, show_left_ui=False, show_right_ui=False))
                with viewer.lock():
                    configure_camera(viewer.cam)
            logger = None
            if args.log:
                logger = csv.writer(stack.enter_context(args.log.open("x", newline="")))
                columns = ["elapsed_s", "processing_ms", "event", "paused"]
                for side in ("left", "right"):
                    columns.extend(f"{side}_{field}" for field in
                                   ("detected", "active", "pinch_ratio", "grip_ctrl", "finger_travel_m",
                                    "x_m", "y_m", "z_m", "target_x_m", "target_y_m", "target_z_m"))
                logger.writerow(columns)
            paused = False
            calibrate_at = None
            trial_start = trial_end = None
            event = ""
            start = previous = time.perf_counter()
            timestamp = -1
            study = None
            if args.study:
                from aloha_reach_study import ReachStudy

                study = ReachStudy(stack, args.study, args.participant, args.order, args.practice)
                stack.callback(lambda: study.finish(time.perf_counter(), "session_ended"))
            while viewer is None or viewer.is_running():
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames.")
                capture = time.perf_counter()
                elapsed = capture - previous
                dt = min(elapsed, 0.05)
                previous = capture
                # Infer and draw on the same mirrored frame.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = max(timestamp + 1, int((capture - start) * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                hands, landmarks = hand_samples(landmarker.detect_for_video(image, timestamp),
                                                 frame.shape[1] / frame.shape[0], args.swap_hands)
                active = set()
                calibration_prompt = ""
                if robot:
                    with viewer.lock():
                        if study:
                            allowed = study.before_step(capture, hands, robot)
                            if study.running and study.started != capture:
                                if elapsed > TRACKING_GRACE:
                                    robot.calibrate({})
                                active = robot.update(allowed, dt, elapsed)
                        elif calibrate_at is not None:
                            remaining = calibrate_at - capture
                            if remaining > 0:
                                calibration_prompt = f"Raise both hands: {int(np.ceil(remaining))}"
                            elif all(side in hands for side in SIDES):
                                robot.calibrate(hands)
                                event = "calibrate"
                                calibrate_at = None
                            else:
                                calibration_prompt = "Hold both palms in view to calibrate"
                        elif not paused and trial_start is None:
                            if elapsed > TRACKING_GRACE:
                                robot.calibrate({})
                            active = robot.update(hands, dt, elapsed)
                        robot.step(dt)
                        if study:
                            study.sample(capture, robot, hands, active)
                            study.draw(viewer)
                            calibration_prompt = study.status
                trial_prompt = ""
                if trial_start is not None:
                    remaining = trial_start - capture
                    if remaining > 0:
                        trial_prompt = f"Trial starts in {int(np.ceil(remaining))}"
                    elif all(side in hands for side in SIDES):
                        with viewer.lock():
                            robot.calibrate(hands)
                        event = "trial_mark"
                        trial_start = None
                        trial_end = capture + 12
                    else:
                        trial_prompt = "Hold both palms in view to start the trial"
                if trial_end is not None:
                    remaining = trial_end - capture
                    if remaining > 0:
                        trial_prompt = f"TRIAL ACTIVE  {int(np.ceil(remaining))} s"
                    else:
                        event = "trial_mark"
                        trial_end = None
                processing_ms = 1000 * (time.perf_counter() - capture)
                if logger:
                    row = [capture - start, processing_ms, event, int(paused)]
                    for side in SIDES:
                        row.extend([int(side in hands), int(side in active),
                                    hands[side][1] if side in hands else ""])
                        if robot:
                            arm = robot.arms[side]
                            row.extend([robot.data.ctrl[arm.gripper],
                                        robot.data.qpos[arm.finger_qpos].sum(),
                                        *robot.data.site_xpos[arm.site],
                                        *(arm.target if arm.target is not None else [""] * 3)])
                        else:
                            row.extend([""] * 8)
                    logger.writerow(row)
                event = ""
                if viewer:
                    viewer.sync()
                draw_overlay(frame, landmarks, robot, paused, calibration_prompt or trial_prompt,
                             study=study is not None)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if args.duration and capture - start >= args.duration:
                    break
                if robot:
                    with viewer.lock():
                        if study:
                            if key == ord("n"):
                                study.prepare(time.perf_counter(), robot)
                            elif key == ord("r"):
                                study.finish(time.perf_counter(), "operator_abort")
                                robot.reset()
                                if study.index < len(study.schedule):
                                    study.status = "Reset | N starts next reach"
                        elif key == ord("m") and logger and not paused and calibrate_at is None:
                            if trial_start is None and trial_end is None:
                                trial_start = time.perf_counter() + 3
                        elif key == ord("c") and not paused:
                            robot.calibrate({})
                            calibrate_at = time.perf_counter() + 3
                            event = "calibration_requested"
                        elif key == ord("p"):
                            calibrate_at = None
                            paused = not paused
                            robot.calibrate({})
                            event = "pause" if paused else "resume"
                        elif key == ord("r"):
                            calibrate_at = None
                            robot.reset()
                            event = "reset"
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tracking-only", action="store_true")
    modes.add_argument("--check", action="store_true", help="Run the camera-free verification")
    modes.add_argument("--study", type=Path, help="Run target-reaching trials in a new output folder")
    parser.add_argument("--participant", help="Pseudonymous participant ID, e.g. P01")
    parser.add_argument("--order", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--practice", action="store_true", help="Label study trials as practice")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--swap-hands", action=argparse.BooleanOptionalAction, default=True,
        help="Reverse MediaPipe's handedness labels (enabled for the integrated webcam)",
    )
    props = parser.add_mutually_exclusive_group()
    props.add_argument("--objects", action="store_true", help="Include the original experimental cube and bar")
    props.add_argument("--grasp", action="store_true", help="Place a graspable cube near the left gripper")
    parser.add_argument("--log", type=Path, help="Write frame metrics to a new CSV")
    parser.add_argument("--duration", type=float, help="Stop after this many seconds of live capture")
    args = parser.parse_args()
    if args.study and (args.objects or args.grasp
                       or not re.fullmatch(r"P[0-9]{2,4}", args.participant or "")):
        parser.error("--study requires a pseudonymous --participant such as P01 and the plain scene")
    if args.grasp and args.tracking_only:
        parser.error("--grasp requires the simulation")
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be a positive finite number")
    if args.check:
        from aloha_pilot_check import run_check, run_grasp_check

        if args.grasp:
            run_grasp_check()
        else:
            run_check(args.objects)
    else:
        try:
            live(args)
        except (RuntimeError, OSError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
