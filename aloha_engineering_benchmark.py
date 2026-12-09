"""Measure ALOHA performance with scripted hand inputs and injected tracking loss."""
import argparse
import csv
from pathlib import Path

import numpy as np

from aloha_live_hands import Teleoperation
from aloha_reach_study import DWELL, OFFSETS, RADIUS, SIDES


# World target offsets (m) and independently specified, signed hand-feature offsets.
# Mirror the lateral component for right-side tasks.
REACHES = (
    ("vertical", (0., 0., .075), (0., 0., .14)),
    ("diagonal", (.035, -.050, .075), (.07, -.16, .14)),
    ("depth", (0., .075, 0.), (0., .19, 0.)),
    ("workspace_edge", (.095, -.055, .080), (.21, -.20, .17)),
)
CONTROLLERS = {
    "C1": (False, False),
    "C2": (True, False),
    "C3": (False, True),
    "C4": (True, True),
}


def run_ablation(on_step=None):
    robot = Teleoperation()
    dt = 1 / 30
    neutral = np.array([0., -2.5, 0.])
    ramp = np.clip(np.arange(1, 151) / 24, 0, 1)[:, None, None]
    common_signs = np.array([1, -1, -1])
    for layout in ("left", "right", "both"):
        sides = [side for side in SIDES if layout in (side.lower(), "both")]
        sites = [robot.arms[side].site for side in sides]
        mirrors = np.array([[1 if side == "Left" else -1, 1, 1] for side in sides])
        for task, target_offset, feature_offset in REACHES:
            for profile in ("clean", "noisy"):
                features = ramp * (mirrors * feature_offset)
                if profile == "noisy":
                    # Same draw for every controller on this task, independent of execution order.
                    rng = np.random.default_rng(485)
                    features += rng.normal(0, [.008, .018, .008], size=features.shape)
                trace = neutral + features * common_signs
                for condition, (mapping, controls) in CONTROLLERS.items():
                    robot.reset()
                    robot.calibrate({side: (neutral, .7) for side in sides})
                    start = robot.data.site_xpos[sites].copy()
                    target_deltas = mirrors * target_offset
                    targets = start + target_deltas
                    directions = target_deltas / np.linalg.norm(target_deltas, axis=1, keepdims=True)
                    positions = []
                    for sample in trace:
                        active = robot.update(dict(zip(sides, ((point, .7) for point in sample))),
                                              dt, improved_mapping=mapping,
                                              control_improvements=controls)
                        if len(active) != len(sides):
                            raise RuntimeError(f"Unexpected inactive arm in {condition}/{layout}/{task}")
                        robot.step(dt)
                        positions.append(robot.data.site_xpos[sites].copy())
                        if on_step is not None:
                            on_step(condition, layout, task, profile, robot, targets)
                    positions = np.asarray(positions)
                    if not np.isfinite(positions).all():
                        raise RuntimeError(f"Nonfinite site position in {condition}/{layout}/{task}")
                    errors = np.linalg.norm(positions - targets, axis=2)
                    within = (errors <= RADIUS).all(axis=1)
                    # Inclusive endpoints span a full second, rather than 30 samples spanning 29 intervals.
                    dwell_samples = round(DWELL / dt) + 1
                    successes = np.flatnonzero(
                        np.convolve(within, np.ones(dwell_samples, dtype=int), mode="valid")
                        == dwell_samples
                    )
                    projected_motion = np.sum((positions - start) * directions, axis=2)
                    crossings = [np.flatnonzero(values >= .005) for values in projected_motion.T]
                    delay = max((indices[0] + 1) * dt for indices in crossings) if all(
                        len(indices) for indices in crossings) else None
                    hold = positions[-60:]
                    jitter = np.sqrt(np.mean(np.sum((hold - hold.mean(axis=0)) ** 2, axis=2), axis=0))
                    yield {
                        "input_source": "scripted_hand_input",
                        "condition": condition,
                        "layout": layout,
                        "task": task,
                        "profile": profile,
                        "success": int(bool(len(successes))),
                        "completion_s": round((successes[0] + dwell_samples) * dt, 4)
                        if len(successes) else None,
                        "final_max_error_mm": round(1000 * float(errors[-1].max()), 3),
                        "hold_max_rms_jitter_mm": round(1000 * float(jitter.max()), 3),
                        "response_delay_ms": round(1000 * delay, 1) if delay is not None else None,
                    }


def run():
    robot = Teleoperation()
    neutral = np.array([0., -2.5, 0.])
    dt = 1 / 30
    for condition in ("left", "right", "both"):
        sides = [s for s in SIDES if condition in (s.lower(), "both")]
        for pair, offset in enumerate(OFFSETS, 1):
            for scenario in ("continuous", "100ms_loss", "500ms_loss"):
                robot.reset()
                hands = {side: (neutral.copy(), .7) for side in sides}
                robot.calibrate(hands)
                sites = [robot.arms[s].site for s in sides]
                start = robot.data.site_xpos[sites].copy()
                targets = start + np.array([np.asarray(offset) * [1 if s == "Left" else -1, 1, 1]
                                            for s in sides])
                goals = [(target - robot.arms[s].anchor) / [.55, -.28, -.55]
                         for s, target in zip(sides, targets)]
                inside_since = completion = None
                lost_pose = drift = None
                first_active_after_loss = None
                missing_frames = {"continuous": 0, "100ms_loss": 3, "500ms_loss": 15}[scenario]
                # Drop the first active hand during an identical movement approach.
                for frame in range(1, 151):
                    progress = min(frame / 24, 1.)
                    samples = {s: (neutral + progress * goal, .7) for s, goal in zip(sides, goals)}
                    if 7 <= frame < 7 + missing_frames:
                        if lost_pose is None:
                            lost_pose = robot.data.site_xpos[sites[0]].copy()
                            drift = 0.
                        del samples[sides[0]]
                    active = robot.update(samples, dt)
                    robot.step(dt)
                    actual = robot.data.site_xpos[sites]
                    errors = np.linalg.norm(actual - targets, axis=1)
                    if 7 <= frame < 7 + missing_frames:
                        drift = max(drift, float(np.linalg.norm(actual[0] - lost_pose)))
                    if missing_frames and frame >= 7 + missing_frames and sides[0] in active:
                        if first_active_after_loss is None:
                            first_active_after_loss = (frame - 7 - missing_frames) * dt
                    if np.max(errors) <= RADIUS:
                        if inside_since is None:
                            inside_since = frame
                        if completion is None and (frame - inside_since) * dt >= DWELL:
                            completion = frame * dt
                    else:
                        inside_since = None
                yield {
                    "input_source": "scripted_hand_input",
                    "condition": condition,
                    "target_pair": pair,
                    "scenario": scenario,
                    "missing_frames": missing_frames,
                    "reached_with_1s_dwell": int(completion is not None),
                    "completion_s": completion,
                    "final_max_error_mm": round(1000 * float(np.max(errors)), 2),
                    "peak_loss_drift_mm": None if drift is None else round(1000 * drift, 3),
                    "resume_after_return_s": first_active_after_loss,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ablation", action="store_true", help="Run the four-controller reaching comparison")
    args = parser.parse_args()
    rows = list(run_ablation() if args.ablation else run())
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.ablation:
        fields = ("final_max_error_mm", "hold_max_rms_jitter_mm", "response_delay_ms")
        for profile in ("clean", "noisy"):
            for condition in CONTROLLERS:
                group = [row for row in rows if row["condition"] == condition and row["profile"] == profile]
                medians = []
                for field in fields:
                    values = [row[field] for row in group if row[field] is not None]
                    medians.append(round(float(np.median(values)), 3) if values else "N/A")
                print(profile, condition, sum(row["success"] for row in group), "/", len(group),
                      "median error / jitter / delay:", *medians)
        return
    for scenario in ("continuous", "100ms_loss", "500ms_loss"):
        group = [r for r in rows if r["scenario"] == scenario]
        print(scenario, sum(r["reached_with_1s_dwell"] for r in group), "/", len(group),
              "median final error (mm)", np.median([r["final_max_error_mm"] for r in group]))


if __name__ == "__main__":
    main()
