import time
import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer


XML = r"""
<mujoco model="dual_arm_pilot">

    <compiler angle="radian" autolimits="true"/>

    <option timestep="0.01" gravity="0 0 -9.81"/>

    <visual>
        <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8"/>
    </visual>

    <worldbody>

        <geom name="floor"
              type="plane"
              size="3 3 0.1"
              rgba="0.9 0.9 0.9 1"/>

        <!-- LEFT ARM -->
        <body name="left_base" pos="-0.55 0 0.05">

            <geom type="cylinder"
                  size="0.08 0.05"
                  pos="0 0 0.05"
                  rgba="0.1 0.5 0.8 1"/>

            <body name="left_upper" pos="0 0 0.10">

                <joint name="left_shoulder"
                       type="hinge"
                       axis="0 1 0"
                       range="-1.2 1.2"
                       damping="2"/>

                <geom type="capsule"
                      fromto="0 0 0 0 0 0.45"
                      size="0.045"
                      rgba="0.2 0.6 0.9 1"/>

                <body name="left_forearm" pos="0 0 0.45">

                    <joint name="left_elbow"
                           type="hinge"
                           axis="0 1 0"
                           range="-1.5 1.5"
                           damping="2"/>

                    <geom type="capsule"
                          fromto="0 0 0 0 0 0.40"
                          size="0.04"
                          rgba="0.3 0.7 1.0 1"/>

                    <site name="left_ee"
                          pos="0 0 0.40"
                          size="0.045"
                          rgba="1 0.3 0.3 1"/>
                </body>

            </body>
        </body>


        <!-- RIGHT ARM -->
        <body name="right_base" pos="0.55 0 0.05">

            <geom type="cylinder"
                  size="0.08 0.05"
                  pos="0 0 0.05"
                  rgba="0.2 0.7 0.3 1"/>

            <body name="right_upper" pos="0 0 0.10">

                <joint name="right_shoulder"
                       type="hinge"
                       axis="0 1 0"
                       range="-1.2 1.2"
                       damping="2"/>

                <geom type="capsule"
                      fromto="0 0 0 0 0 0.45"
                      size="0.045"
                      rgba="0.3 0.8 0.4 1"/>

                <body name="right_forearm" pos="0 0 0.45">

                    <joint name="right_elbow"
                           type="hinge"
                           axis="0 1 0"
                           range="-1.5 1.5"
                           damping="2"/>

                    <geom type="capsule"
                          fromto="0 0 0 0 0 0.40"
                          size="0.04"
                          rgba="0.4 0.9 0.5 1"/>

                    <site name="right_ee"
                          pos="0 0 0.40"
                          size="0.045"
                          rgba="1 0.3 0.3 1"/>
                </body>

            </body>
        </body>

    </worldbody>


    <actuator>

        <position name="left_shoulder_motor"
                  joint="left_shoulder"
                  kp="60"
                  ctrlrange="-1.2 1.2"/>

        <position name="left_elbow_motor"
                  joint="left_elbow"
                  kp="60"
                  ctrlrange="-1.5 1.5"/>

        <position name="right_shoulder_motor"
                  joint="right_shoulder"
                  kp="60"
                  ctrlrange="-1.2 1.2"/>

        <position name="right_elbow_motor"
                  joint="right_elbow"
                  kp="60"
                  ctrlrange="-1.5 1.5"/>

    </actuator>

</mujoco>
"""


model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

left_shoulder_act = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_shoulder_motor"
)

left_elbow_act = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_elbow_motor"
)

right_shoulder_act = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_shoulder_motor"
)

right_elbow_act = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_elbow_motor"
)


left_joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "left_shoulder"
)

right_joint = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "right_shoulder"
)

left_qpos = model.jnt_qposadr[left_joint]
right_qpos = model.jnt_qposadr[right_joint]


rng = np.random.default_rng(7)

alpha = 0.10

filtered_left = 0.0
filtered_right = 0.0

times = []

clean_left_log = []
clean_right_log = []

raw_left_log = []
raw_right_log = []

filtered_left_log = []
filtered_right_log = []

actual_left_log = []
actual_right_log = []


DURATION = 8.0


with mujoco.viewer.launch_passive(model, data) as viewer:

    viewer.cam.lookat[:] = [0, 0, 0.45]
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -20

    while viewer.is_running() and data.time < DURATION:

        step_start = time.time()

        t = data.time

        # Intended coordinated motion.
        # The shoulders move in opposite directions.
        clean_left = 0.5 * np.sin(0.6 * t)
        clean_right = -clean_left

        # Simulate camera / hand tracking noise.
        raw_left = clean_left + rng.normal(0, 0.09)
        raw_right = clean_right + rng.normal(0, 0.09)

        # Low-pass filtering.
        filtered_left = (
            (1 - alpha) * filtered_left
            + alpha * raw_left
        )

        filtered_right = (
            (1 - alpha) * filtered_right
            + alpha * raw_right
        )

        # Shoulder commands use filtered simulated hand signals.
        data.ctrl[left_shoulder_act] = filtered_left
        data.ctrl[right_shoulder_act] = filtered_right

        # Elbows also move so the arms visibly articulate.
        data.ctrl[left_elbow_act] = (
            0.45 + 0.15 * np.sin(0.6 * t + 0.5)
        )

        data.ctrl[right_elbow_act] = (
            -0.45 - 0.15 * np.sin(0.6 * t + 0.5)
        )

        mujoco.mj_step(model, data)

        viewer.sync()

        times.append(t)

        clean_left_log.append(clean_left)
        clean_right_log.append(clean_right)

        raw_left_log.append(raw_left)
        raw_right_log.append(raw_right)

        filtered_left_log.append(filtered_left)
        filtered_right_log.append(filtered_right)

        actual_left_log.append(data.qpos[left_qpos])
        actual_right_log.append(data.qpos[right_qpos])

        remaining = model.opt.timestep - (
            time.time() - step_start
        )

        if remaining > 0:
            time.sleep(remaining)


times = np.array(times)

clean_left_log = np.array(clean_left_log)
clean_right_log = np.array(clean_right_log)

raw_left_log = np.array(raw_left_log)
raw_right_log = np.array(raw_right_log)

filtered_left_log = np.array(filtered_left_log)
filtered_right_log = np.array(filtered_right_log)

actual_left_log = np.array(actual_left_log)
actual_right_log = np.array(actual_right_log)


# -------------------------------
# Preliminary quantitative results
# -------------------------------

raw_rmse = np.sqrt(
    np.mean((raw_left_log - clean_left_log) ** 2)
)

filtered_rmse = np.sqrt(
    np.mean((filtered_left_log - clean_left_log) ** 2)
)

raw_jitter = np.mean(
    np.abs(np.diff(raw_left_log))
)

filtered_jitter = np.mean(
    np.abs(np.diff(filtered_left_log))
)

# Because the intended motions are mirrored,
# left + right should ideally equal zero.
raw_sync_error = np.mean(
    np.abs(raw_left_log + raw_right_log)
)

filtered_sync_error = np.mean(
    np.abs(filtered_left_log + filtered_right_log)
)


print("\nPRELIMINARY PILOT RESULTS")
print("-------------------------")

print(f"Raw input RMSE:       {raw_rmse:.4f} rad")
print(f"Filtered input RMSE:  {filtered_rmse:.4f} rad")

print(f"Raw jitter:           {raw_jitter:.4f}")
print(f"Filtered jitter:      {filtered_jitter:.4f}")

print(f"Raw sync error:       {raw_sync_error:.4f} rad")
print(f"Filtered sync error:  {filtered_sync_error:.4f} rad")


# -------------------------------
# Save CSV
# -------------------------------

results = np.column_stack([
    times,
    clean_left_log,
    raw_left_log,
    filtered_left_log,
    actual_left_log,
    clean_right_log,
    raw_right_log,
    filtered_right_log,
    actual_right_log
])

np.savetxt(
    "pilot_results.csv",
    results,
    delimiter=",",
    header=(
        "time,"
        "clean_left,"
        "raw_left,"
        "filtered_left,"
        "actual_left,"
        "clean_right,"
        "raw_right,"
        "filtered_right,"
        "actual_right"
    ),
    comments=""
)


# -------------------------------
# Plot preliminary result
# -------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    times,
    clean_left_log,
    label="Intended motion"
)

plt.plot(
    times,
    raw_left_log,
    label="Noisy input",
    alpha=0.45
)

plt.plot(
    times,
    filtered_left_log,
    label="Filtered input"
)

plt.plot(
    times,
    actual_left_log,
    label="MuJoCo arm motion",
    linestyle="--"
)

plt.xlabel("Time (s)")
plt.ylabel("Shoulder Joint Angle (rad)")
plt.title("Pilot Test: Effect of Filtering on Simulated Hand Input")

plt.legend()
plt.tight_layout()

plt.savefig(
    "pilot_results.png",
    dpi=300
)

plt.show()

print("\nSaved:")
print("pilot_results.csv")
print("pilot_results.png")