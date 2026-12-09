"""Target-reaching trials for the unchanged webcam controller."""
import csv
from datetime import datetime, timezone
from itertools import permutations

import mujoco
import numpy as np

SIDES = ("Left", "Right")
ORDERS = tuple(permutations(("left", "right", "both")))
OFFSETS = ((0, 0, .075), (.025, -.025, .075), (-.025, .025, .075))
RADIUS = .05
DWELL = 1.0
LIMIT = 20.0
MAX_GAP = .15
FIELDS = ("target_x_m", "target_y_m", "target_z_m", "x_m", "y_m", "z_m",
          "error_m", "detected", "active")


class ReachStudy:
    def __init__(self, stack, folder, participant, order, practice=False):
        folder.mkdir(parents=True, exist_ok=False)
        self.frames_file = stack.enter_context((folder / "frames.csv").open("x", newline=""))
        self.trials_file = stack.enter_context((folder / "trials.csv").open("x", newline=""))
        self.frames = csv.writer(self.frames_file)
        self.trials = csv.writer(self.trials_file)
        keys = ["participant", "trial", "condition", "target_pair", "session_type"]
        self.frames.writerow(keys + ["time_s", "elapsed_s", "dwell_s"] +
                             [f"{s.lower()}_{field}" for s in SIDES for field in FIELDS])
        self.trials.writerow(keys + ["start_utc", "end_utc", "start_s", "end_s",
                                    "duration_s", "completion_s", "success", "outcome",
                                    "tolerance_m", "required_dwell_s", "time_limit_s"])
        self.participant = participant
        self.schedule = [(condition, pair) for condition in ORDERS[order - 1]
                         for pair in range(len(OFFSETS))]
        self.session_type = "practice" if practice else "measured"
        self.index = 0
        self.status = f"N starts trial 1: {self.schedule[0][0]}"
        self.pending = None
        self.started = None
        self.targets = {}
        self.previous = self.inside_since = None

    @property
    def running(self):
        return self.started is not None

    @property
    def key(self):
        condition, pair = self.schedule[self.index]
        return [self.participant, self.index + 1, condition, pair + 1, self.session_type]

    def prepare(self, now, robot):
        if self.running or self.index == len(self.schedule):
            return
        robot.reset()
        condition, pair = self.schedule[self.index]
        self.targets = {}
        for side in SIDES:
            if condition in (side.lower(), "both"):
                offset = np.array(OFFSETS[pair]) * [1 if side == "Left" else -1, 1, 1]
                self.targets[side] = robot.data.site_xpos[robot.arms[side].site].copy() + offset
        self.pending = now + 3

    def before_step(self, now, hands, robot):
        if self.running:
            condition = self.schedule[self.index][0]
            return {side: hand for side, hand in hands.items() if condition in (side.lower(), "both")}
        if self.pending is None:
            return {}
        remaining = self.pending - now
        condition = self.schedule[self.index][0]
        self.status = (f"{condition.upper()} | Raise both hands: {int(np.ceil(remaining))}" if remaining > 0
                       else "Hold both palms in view")
        if remaining <= 0 and all(side in hands for side in SIDES):
            robot.calibrate(hands)
            self.started = now
            self.start_utc = datetime.now(timezone.utc).isoformat()
            self.pending = None
            self.previous = self.inside_since = None
        return {}

    def sample(self, now, robot, hands, active):
        if not self.running:
            return
        elapsed = now - self.started
        row = []
        errors = []
        for side in SIDES:
            actual = robot.data.site_xpos[robot.arms[side].site]
            target = self.targets.get(side)
            error = "" if target is None else float(np.linalg.norm(actual - target))
            if target is not None:
                errors.append(error)
            row.extend([*([""] * 3 if target is None else target), *actual, error,
                        int(side in hands), int(side in active)])
        inside = all(error <= RADIUS for error in errors)
        if inside and (self.inside_since is None or now - self.previous > MAX_GAP):
            self.inside_since = now
        elif not inside:
            self.inside_since = None
        self.previous = now
        dwell = 0 if self.inside_since is None else now - self.inside_since
        self.frames.writerow(self.key + [now, elapsed, dwell] + row)
        condition = self.schedule[self.index][0]
        self.status = (f"GO {condition.upper()} | {max(0, LIMIT - elapsed):.1f}s | "
                       f"Hold {min(dwell, DWELL):.1f}/1.0s")
        if dwell >= DWELL and elapsed <= LIMIT:
            self.finish(now, "success")
        elif elapsed >= LIMIT:
            self.finish(now, "timeout")

    def finish(self, now, outcome):
        if not self.running:
            self.pending = None
            self.targets.clear()
            return
        duration = now - self.started
        success = outcome == "success"
        self.trials.writerow(self.key + [self.start_utc, datetime.now(timezone.utc).isoformat(),
                                        self.started, now, duration, duration if success else "",
                                        int(success), outcome, RADIUS, DWELL, LIMIT])
        self.trials_file.flush()
        self.frames_file.flush()
        self.started = None
        self.index += 1
        if self.index == len(self.schedule):
            self.status = f"{outcome.capitalize()} | Session finished"
        else:
            self.status = (f"{outcome.capitalize()} | N starts trial {self.index + 1}: "
                           f"{self.schedule[self.index][0]}")

    def draw(self, viewer):
        scene = viewer.user_scn
        if scene is None:
            return
        scene.ngeom = 0
        for side, target in self.targets.items():
            rgba = [0.2, 1, 0.3, .32] if side == "Left" else [.25, .65, 1, .32]
            for radius, color in ((RADIUS, rgba), (.007, [*rgba[:3], 1])):
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.full(3, radius), target, np.eye(3).ravel(),
                                    np.array(color, dtype=np.float32))
                scene.ngeom += 1
