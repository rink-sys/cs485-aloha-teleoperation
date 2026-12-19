"""Repeatable camera-free checks for the live ALOHA controller."""

from types import SimpleNamespace

import mediapipe as mp
import mujoco
import numpy as np


def run_check(objects=False):
    from aloha_live_hands import ARM_RATE, GRIP_RATE, Teleoperation, create_landmarker, hand_samples

    robot = Teleoperation(objects)
    model, data = robot.model, robot.data
    dt = 1 / 30
    sites = [arm.site for arm in robot.arms.values()]
    for side, arm in robot.arms.items():
        print(f"{side}: joints {arm.joints.tolist()}, arm actuators {arm.actuators.tolist()}, "
              f"gripper {arm.gripper} [{arm.grip_low}, {arm.grip_high}], site {arm.site}")
    print("Arm target bounds (rad):", robot.arms["Left"].low, robot.arms["Left"].high)

    raw = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, raw, robot.key)
    mujoco.mj_forward(model, raw)
    startup = data.site_xpos[sites].copy()
    print("Neutral-to-settled travel (mm):", np.round(
        1000 * np.linalg.norm(startup - raw.site_xpos[sites], axis=1), 2))
    settle_drift = np.zeros(2)
    for _ in range(60):
        robot.step(dt)
        settle_drift = np.maximum(settle_drift, np.linalg.norm(data.site_xpos[sites] - startup, axis=1))
    print("Peak post-settle drift over 2 s (mm):", np.round(1000 * settle_drift, 3))
    np.testing.assert_array_less(settle_drift, 0.001)

    neutral = np.array([0.0, -2.5, 0.0])
    for side, arm in robot.arms.items():
        other = robot.arms["Right" if side == "Left" else "Left"]
        for axis, offset in enumerate((0.10, 0.14, -0.10)):
            robot.reset()
            robot.calibrate({side: (neutral, 0.7)})
            initial = data.site_xpos[arm.site].copy()
            other_ctrl = data.ctrl[np.r_[other.actuators, other.gripper]].copy()
            position = neutral.copy()
            position[axis] += offset
            for _ in range(60):
                previous = data.ctrl.copy()
                assert robot.update({side: (position, 0.7)}, dt) == {side}
                change = abs(data.ctrl - previous)
                assert np.max(change[arm.actuators]) <= ARM_RATE * dt + 1e-9
                assert change[arm.gripper] <= GRIP_RATE * dt + 1e-9
                np.testing.assert_array_less(arm.low - 1e-9, data.ctrl[arm.actuators])
                np.testing.assert_array_less(data.ctrl[arm.actuators], arm.high + 1e-9)
                robot.step(dt)
            displacement = data.site_xpos[arm.site] - initial
            print(f"{side} {'XYZ'[axis]} trial travel (mm):", np.round(1000 * displacement, 2))
            assert displacement[axis] * (1 if axis != 1 else -1) > 0.020
            np.testing.assert_array_equal(data.ctrl[np.r_[other.actuators, other.gripper]], other_ctrl)
        open_travel = data.qpos[arm.finger_qpos].sum()
        for _ in range(60):
            robot.update({side: (position, 0.1)}, dt)
            robot.step(dt)
        closed_travel = data.qpos[arm.finger_qpos].sum()
        robot.update({side: (position, 0.42)}, dt)
        assert arm.closed
        assert open_travel - closed_travel > 0.05
        print(f"{side} summed finger travel open / pinched (mm): "
              f"{1000 * open_travel:.2f} / {1000 * closed_travel:.2f}")
        held = data.ctrl.copy()
        lost_pose = data.site_xpos[arm.site].copy()
        assert robot.update({}, dt) == set()
        np.testing.assert_array_equal(data.ctrl, held)
        assert robot.update({side: (position, 0.1)}, dt) == {side}
        held = data.ctrl.copy()
        for _ in range(9):
            assert robot.update({}, dt) == set()
        assert robot.update({side: (neutral, 0.7)}, dt) == set()
        for _ in range(60):
            robot.step(dt)
        np.testing.assert_array_equal(data.ctrl, held)
        print(f"{side} drift after loss over 2 s (mm): "
              f"{1000 * np.linalg.norm(data.site_xpos[arm.site] - lost_pose):.3f}")

    robot.reset()
    robot.calibrate({side: (neutral, 0.7) for side in robot.arms})
    start = data.site_xpos[sites].copy()
    for _ in range(60):
        assert len(robot.update({"Left": (neutral + [0, 0, -0.08], 0.7),
                                 "Right": (neutral + [0, 0, 0.08], 0.1)}, dt)) == 2
        robot.step(dt)
    bilateral = data.site_xpos[sites, 2] - start[:, 2]
    assert bilateral[0] > 0.02 and bilateral[1] < -0.02
    print("Bilateral opposite Z travel (mm):", np.round(1000 * bilateral, 2))

    # Simulate detector reordering and duplicate/ambiguous handedness.
    left = [SimpleNamespace(x=i / 40, y=0.2) for i in range(21)]
    right = [SimpleNamespace(x=0.3 + i / 40, y=0.6) for i in range(21)]
    result = SimpleNamespace(hand_landmarks=[right, left],
                             handedness=[[SimpleNamespace(score=0.99, category_name=side)]
                                         for side in ("Right", "Left")])
    _, landmarks = hand_samples(result, 16 / 9)
    assert landmarks["Left"] is left and landmarks["Right"] is right
    _, landmarks = hand_samples(result, 16 / 9, swap=True)
    assert landmarks["Left"] is right and landmarks["Right"] is left
    result.handedness[0][0].category_name = "Left"
    assert not hand_samples(result, 16 / 9)[0]

    with create_landmarker() as landmarker:
        blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((240, 320, 3), np.uint8))
        assert not hand_samples(landmarker.detect_for_video(blank, 0), 4 / 3)[0]
    print("PASS: camera-free physics/controller checks and MediaPipe blank-frame smoke test.")


def run_grasp_check():
    from aloha_live_hands import Teleoperation

    robot = Teleoperation(grasp=True)
    cube = robot.data.body("grasp_cube")
    cube_geom = robot.model.geom("grasp_cube").id
    start_height = cube.xpos[2]
    robot.calibrate({"Left": (np.zeros(3), .7)})
    stages = (
        ([0, 0, 0], .7),
        ([.04, 0, .07], .7),
        ([.04, 0, .07], .1),
        ([.04, 0, -.03], .1),
        ([.04, 0, -.03], .7),
    )
    heights = []
    for index, (position, pinch) in enumerate(stages):
        for _ in range(60):
            robot.update({"Left": (np.array(position), pinch)}, 1 / 30)
            robot.step(1 / 30)
        heights.append(cube.xpos[2])
        if index == 3:
            contact_geoms = {robot.model.geom(int(geom)).name
                             for contact in robot.data.contact if cube_geom in contact.geom
                             for geom in contact.geom if geom != cube_geom}
            assert any(name.startswith("left/left_g") for name in contact_geoms)
            assert any(name.startswith("left/right_g") for name in contact_geoms)
            assert "grasp_stand" not in contact_geoms
    assert heights[3] - start_height > .04, heights
    assert heights[3] - heights[4] > .04, heights
    robot.reset()
    np.testing.assert_allclose(cube.xpos[2], start_height, atol=.001)
    print(f"PASS: both fingers contacted the cube, lifted it "
          f"{1000 * (heights[3] - start_height):.1f} mm, and released it.")
