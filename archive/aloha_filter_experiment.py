import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco_menagerie as mm


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

DURATION = 8.0
CAMERA_RATE = 30.0       # approximate webcam tracking rate
NOISE_STD = 0.08         # synthetic hand-tracking noise (rad)
ALPHA = 0.18             # low-pass filter strength
SEED = 7


# ---------------------------------------------------------
# LOAD ALOHA
# ---------------------------------------------------------

model = mm.load("aloha")


def actuator_id(name):
    return mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )


def joint_id(name):
    return mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )


# Arms
LW = actuator_id("left/waist")
LS = actuator_id("left/shoulder")

RW = actuator_id("right/waist")
RS = actuator_id("right/shoulder")


# Grippers
LG = actuator_id("left/gripper")
RG = actuator_id("right/gripper")


# Shoulder joints
LS_JOINT = joint_id("left/shoulder")
RS_JOINT = joint_id("right/shoulder")

LS_QPOS = model.jnt_qposadr[LS_JOINT]
RS_QPOS = model.jnt_qposadr[RS_JOINT]


# ---------------------------------------------------------
# GET OFFICIAL NEUTRAL POSE
# ---------------------------------------------------------

temp_data = mujoco.MjData(model)

mujoco.mj_resetDataKeyframe(
    model,
    temp_data,
    0
)

neutral_ctrl = temp_data.ctrl.copy()

neutral_left_shoulder = neutral_ctrl[LS]
neutral_right_shoulder = neutral_ctrl[RS]


# ---------------------------------------------------------
# GENERATE SYNTHETIC TWO-HAND INPUT
# ---------------------------------------------------------

camera_times = np.arange(
    0,
    DURATION + 1 / CAMERA_RATE,
    1 / CAMERA_RATE
)

# Intended human hand motion
motion = 0.25 * np.sin(
    2 * np.pi * 0.25 * camera_times
)

clean_left = neutral_left_shoulder + motion
clean_right = neutral_right_shoulder - motion


rng = np.random.default_rng(SEED)

raw_left = (
    clean_left
    + rng.normal(
        0,
        NOISE_STD,
        len(camera_times)
    )
)

raw_right = (
    clean_right
    + rng.normal(
        0,
        NOISE_STD,
        len(camera_times)
    )
)


# ---------------------------------------------------------
# LOW-PASS FILTER
# ---------------------------------------------------------

filtered_left = np.zeros_like(raw_left)
filtered_right = np.zeros_like(raw_right)

filtered_left[0] = raw_left[0]
filtered_right[0] = raw_right[0]


for i in range(1, len(raw_left)):

    filtered_left[i] = (
        ALPHA * raw_left[i]
        + (1 - ALPHA) * filtered_left[i - 1]
    )

    filtered_right[i] = (
        ALPHA * raw_right[i]
        + (1 - ALPHA) * filtered_right[i - 1]
    )


# ---------------------------------------------------------
# CLAMP TARGETS TO ALOHA LIMITS
# ---------------------------------------------------------

def clamp_actuator(values, actuator):

    low = model.actuator_ctrlrange[
        actuator, 0
    ]

    high = model.actuator_ctrlrange[
        actuator, 1
    ]

    return np.clip(
        values,
        low,
        high
    )


clean_left = clamp_actuator(
    clean_left,
    LS
)

clean_right = clamp_actuator(
    clean_right,
    RS
)

raw_left = clamp_actuator(
    raw_left,
    LS
)

raw_right = clamp_actuator(
    raw_right,
    RS
)

filtered_left = clamp_actuator(
    filtered_left,
    LS
)

filtered_right = clamp_actuator(
    filtered_right,
    RS
)


# ---------------------------------------------------------
# RUN ONE CONDITION
# ---------------------------------------------------------

def run_condition(
    left_commands,
    right_commands
):

    data = mujoco.MjData(model)

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        0
    )

    # Allow robot to settle briefly
    for _ in range(
        int(1.0 / model.opt.timestep)
    ):

        data.ctrl[:] = neutral_ctrl
        mujoco.mj_step(model, data)


    recorded_time = []

    actual_left = []
    actual_right = []

    commanded_left = []
    commanded_right = []


    start_time = data.time


    while (
        data.time - start_time
        < DURATION
    ):

        experiment_time = (
            data.time - start_time
        )

        frame = int(
            experiment_time
            * CAMERA_RATE
        )

        frame = min(
            frame,
            len(left_commands) - 1
        )


        target_left = (
            left_commands[frame]
        )

        target_right = (
            right_commands[frame]
        )


        # Start from neutral
        data.ctrl[:] = neutral_ctrl


        # Turn arms slightly inward so
        # bimanual movement is easier to see
        data.ctrl[LW] = (
            neutral_ctrl[LW] + 0.20
        )

        data.ctrl[RW] = (
            neutral_ctrl[RW] - 0.20
        )


        # Apply shoulder commands
        data.ctrl[LS] = target_left
        data.ctrl[RS] = target_right


        # Keep both grippers partially open
        data.ctrl[LG] = 0.025
        data.ctrl[RG] = 0.025


        mujoco.mj_step(
            model,
            data
        )


        recorded_time.append(
            experiment_time
        )

        commanded_left.append(
            target_left
        )

        commanded_right.append(
            target_right
        )

        actual_left.append(
            data.qpos[LS_QPOS]
        )

        actual_right.append(
            data.qpos[RS_QPOS]
        )


    return (
        np.array(recorded_time),
        np.array(commanded_left),
        np.array(commanded_right),
        np.array(actual_left),
        np.array(actual_right)
    )


# ---------------------------------------------------------
# RUN RAW CONDITION
# ---------------------------------------------------------

(
    t_raw,
    cmd_left_raw,
    cmd_right_raw,
    actual_left_raw,
    actual_right_raw
) = run_condition(
    raw_left,
    raw_right
)


# ---------------------------------------------------------
# RUN FILTERED CONDITION
# ---------------------------------------------------------

(
    t_filtered,
    cmd_left_filtered,
    cmd_right_filtered,
    actual_left_filtered,
    actual_right_filtered
) = run_condition(
    filtered_left,
    filtered_right
)


# ---------------------------------------------------------
# CLEAN TARGET AT SIMULATION RATE
# ---------------------------------------------------------

clean_sim_left = (
    neutral_left_shoulder
    + 0.25
    * np.sin(
        2 * np.pi
        * 0.25
        * t_raw
    )
)

clean_sim_right = (
    neutral_right_shoulder
    - 0.25
    * np.sin(
        2 * np.pi
        * 0.25
        * t_raw
    )
)


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def rmse(actual, target):

    return np.sqrt(
        np.mean(
            (actual - target) ** 2
        )
    )


def jitter(signal):

    return np.mean(
        np.abs(
            np.diff(signal)
        )
    )


# Actual robot tracking error
raw_robot_rmse = (
    rmse(
        actual_left_raw,
        clean_sim_left
    )
    +
    rmse(
        actual_right_raw,
        clean_sim_right
    )
) / 2


filtered_robot_rmse = (
    rmse(
        actual_left_filtered,
        clean_sim_left
    )
    +
    rmse(
        actual_right_filtered,
        clean_sim_right
    )
) / 2


# Actual robot jitter
raw_robot_jitter = (
    jitter(actual_left_raw)
    +
    jitter(actual_right_raw)
) / 2


filtered_robot_jitter = (
    jitter(actual_left_filtered)
    +
    jitter(actual_right_filtered)
) / 2


# Bimanual synchronization error

left_raw_centered = (
    actual_left_raw
    - neutral_left_shoulder
)

right_raw_centered = (
    actual_right_raw
    - neutral_right_shoulder
)

left_filtered_centered = (
    actual_left_filtered
    - neutral_left_shoulder
)

right_filtered_centered = (
    actual_right_filtered
    - neutral_right_shoulder
)


raw_sync_error = np.mean(
    np.abs(
        left_raw_centered
        + right_raw_centered
    )
)

filtered_sync_error = np.mean(
    np.abs(
        left_filtered_centered
        + right_filtered_centered
    )
)


# ---------------------------------------------------------
# PRINT RESULTS
# ---------------------------------------------------------

print()
print(
    "ALOHA BIMANUAL PILOT RESULTS"
)

print(
    "----------------------------"
)

print(
    f"Raw robot RMSE:       "
    f"{raw_robot_rmse:.4f} rad"
)

print(
    f"Filtered robot RMSE:  "
    f"{filtered_robot_rmse:.4f} rad"
)

print(
    f"Raw robot jitter:     "
    f"{raw_robot_jitter:.6f}"
)

print(
    f"Filtered robot jitter:"
    f" {filtered_robot_jitter:.6f}"
)

print(
    f"Raw sync error:       "
    f"{raw_sync_error:.4f} rad"
)

print(
    f"Filtered sync error:  "
    f"{filtered_sync_error:.4f} rad"
)


# Percent improvements

rmse_change = (
    (
        raw_robot_rmse
        - filtered_robot_rmse
    )
    / raw_robot_rmse
    * 100
)

jitter_change = (
    (
        raw_robot_jitter
        - filtered_robot_jitter
    )
    / raw_robot_jitter
    * 100
)

sync_change = (
    (
        raw_sync_error
        - filtered_sync_error
    )
    / raw_sync_error
    * 100
)


print()
print(
    "CHANGE AFTER FILTERING"
)

print(
    "----------------------"
)

print(
    f"RMSE reduction:       "
    f"{rmse_change:.1f}%"
)

print(
    f"Jitter reduction:     "
    f"{jitter_change:.1f}%"
)

print(
    f"Sync error reduction: "
    f"{sync_change:.1f}%"
)


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

results = np.column_stack([
    t_raw,

    clean_sim_left,

    cmd_left_raw,
    actual_left_raw,

    cmd_left_filtered,
    actual_left_filtered,

    clean_sim_right,

    cmd_right_raw,
    actual_right_raw,

    cmd_right_filtered,
    actual_right_filtered
])


np.savetxt(
    "aloha_pilot_results.csv",

    results,

    delimiter=",",

    header=(
        "time,"
        "clean_left,"
        "raw_command_left,"
        "raw_actual_left,"
        "filtered_command_left,"
        "filtered_actual_left,"
        "clean_right,"
        "raw_command_right,"
        "raw_actual_right,"
        "filtered_command_right,"
        "filtered_actual_right"
    ),

    comments=""
)


# ---------------------------------------------------------
# GRAPH
# ---------------------------------------------------------

plt.figure(
    figsize=(10, 5)
)

plt.plot(
    t_raw,
    clean_sim_left,
    label="Intended motion",
    linewidth=2
)

plt.plot(
    t_raw,
    actual_left_raw,
    label="ALOHA: raw input",
    alpha=0.70
)

plt.plot(
    t_filtered,
    actual_left_filtered,
    label="ALOHA: filtered input",
    linewidth=2
)

plt.xlabel(
    "Time (s)"
)

plt.ylabel(
    "Left Shoulder Angle (rad)"
)

plt.title(
    "ALOHA Pilot: Raw vs. Filtered "
    "Bimanual Gesture Input"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "aloha_filter_results.png",
    dpi=300
)

plt.show()


print()
print(
    "Saved:"
)

print(
    "aloha_pilot_results.csv"
)

print(
    "aloha_filter_results.png"
)