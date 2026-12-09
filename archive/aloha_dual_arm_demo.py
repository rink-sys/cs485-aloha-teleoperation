import time
import numpy as np

import mujoco
import mujoco.viewer
import mujoco_menagerie as mm


# -------------------------------------------------
# Load the official ALOHA model
# -------------------------------------------------

model = mm.load("aloha")
data = mujoco.MjData(model)

# Reset to ALOHA's built-in neutral pose.
# The official model includes this keyframe.
mujoco.mj_resetDataKeyframe(model, data, 0)

# Save the neutral actuator commands.
neutral = data.ctrl.copy()

print("Number of actuators:", model.nu)
print("Starting from official ALOHA neutral pose.")


# -------------------------------------------------
# Actuator IDs
# -------------------------------------------------

def actuator_id(name):
    return mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )


LW = actuator_id("left/waist")
LS = actuator_id("left/shoulder")
LE = actuator_id("left/elbow")
LFR = actuator_id("left/forearm_roll")
LWA = actuator_id("left/wrist_angle")
LWR = actuator_id("left/wrist_rotate")
LG = actuator_id("left/gripper")

RW = actuator_id("right/waist")
RS = actuator_id("right/shoulder")
RE = actuator_id("right/elbow")
RFR = actuator_id("right/forearm_roll")
RWA = actuator_id("right/wrist_angle")
RWR = actuator_id("right/wrist_rotate")
RG = actuator_id("right/gripper")


# -------------------------------------------------
# Smooth interpolation helper
# -------------------------------------------------

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# -------------------------------------------------
# Motion sequence
# -------------------------------------------------

DURATION = 14.0


with mujoco.viewer.launch_passive(model, data) as viewer:

    # Nice front view
    viewer.cam.lookat[:] = [0.0, 0.0, 0.25]
    viewer.cam.distance = 1.7
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -20

    while viewer.is_running() and data.time < DURATION:

        start = time.time()
        t = data.time

        # Always begin from neutral
        target = neutral.copy()


        # -----------------------------------------
        # Phase 1: neutral pose
        # 0 - 2 sec
        # -----------------------------------------

        if t < 2.0:
            pass


        # -----------------------------------------
        # Phase 2: both arms move inward
        # 2 - 6 sec
        # -----------------------------------------

        elif t < 6.0:

            s = smoothstep((t - 2.0) / 4.0)

            # Waist rotation:
            # left and right move toward center
            target[LW] = neutral[LW] + 0.45 * s
            target[RW] = neutral[RW] - 0.45 * s

            # Raise shoulders slightly
            target[LS] = neutral[LS] + 0.20 * s
            target[RS] = neutral[RS] + 0.20 * s

            # Bend elbows
            target[LE] = neutral[LE] - 0.25 * s
            target[RE] = neutral[RE] - 0.25 * s

            # Wrist adjustment
            target[LWA] = neutral[LWA] + 0.20 * s
            target[RWA] = neutral[RWA] + 0.20 * s

            # Open both 2-finger grippers
            target[LG] = 0.032
            target[RG] = 0.032


        # -----------------------------------------
        # Phase 3: coordinated movement
        # 6 - 10 sec
        # -----------------------------------------

        elif t < 10.0:

            tau = t - 6.0

            # Keep arms facing inward
            target[LW] = neutral[LW] + 0.45
            target[RW] = neutral[RW] - 0.45

            # Coordinated mirrored shoulder motion
            wave = 0.12 * np.sin(1.4 * tau)

            target[LS] = neutral[LS] + 0.20 + wave
            target[RS] = neutral[RS] + 0.20 + wave

            # Elbows move together
            elbow_wave = 0.12 * np.sin(
                1.4 * tau + 0.7
            )

            target[LE] = neutral[LE] - 0.25 + elbow_wave
            target[RE] = neutral[RE] - 0.25 + elbow_wave

            # Opposite wrist rotations
            wrist_wave = 0.30 * np.sin(1.0 * tau)

            target[LWR] = wrist_wave
            target[RWR] = -wrist_wave

            # Grippers open/close together
            gripper_value = (
                0.019
                + 0.013 * np.sin(1.0 * tau)
            )

            gripper_value = np.clip(
                gripper_value,
                0.004,
                0.034
            )

            target[LG] = gripper_value
            target[RG] = gripper_value


        # -----------------------------------------
        # Phase 4: return to neutral
        # 10 - 14 sec
        # -----------------------------------------

        else:

            s = smoothstep((t - 10.0) / 4.0)

            inward_left = neutral[LW] + 0.45
            inward_right = neutral[RW] - 0.45

            target[LW] = (
                inward_left * (1 - s)
                + neutral[LW] * s
            )

            target[RW] = (
                inward_right * (1 - s)
                + neutral[RW] * s
            )

            target[LS] = (
                (neutral[LS] + 0.20) * (1 - s)
                + neutral[LS] * s
            )

            target[RS] = (
                (neutral[RS] + 0.20) * (1 - s)
                + neutral[RS] * s
            )

            target[LE] = (
                (neutral[LE] - 0.25) * (1 - s)
                + neutral[LE] * s
            )

            target[RE] = (
                (neutral[RE] - 0.25) * (1 - s)
                + neutral[RE] * s
            )

            target[LWA] = (
                (neutral[LWA] + 0.20) * (1 - s)
                + neutral[LWA] * s
            )

            target[RWA] = (
                (neutral[RWA] + 0.20) * (1 - s)
                + neutral[RWA] * s
            )

            target[LG] = neutral[LG]
            target[RG] = neutral[RG]


        # -----------------------------------------
        # Clamp commands to official actuator limits
        # -----------------------------------------

        for i in range(model.nu):

            low = model.actuator_ctrlrange[i, 0]
            high = model.actuator_ctrlrange[i, 1]

            target[i] = np.clip(
                target[i],
                low,
                high
            )


        data.ctrl[:] = target

        mujoco.mj_step(model, data)
        viewer.sync()


        # Run roughly in real time
        elapsed = time.time() - start
        sleep_time = model.opt.timestep - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)


print("ALOHA dual-arm demonstration complete.")