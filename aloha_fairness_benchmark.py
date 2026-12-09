"""Offline matched-input and matched-intention ALOHA evaluation."""
import argparse
import csv
from pathlib import Path
from statistics import median

import mujoco
import numpy as np

from aloha_engineering_benchmark import REACHES
from aloha_live_hands import SIDES, Teleoperation

DT = 1 / 30
FRAMES = 150
DWELL_SAMPLES = 31
TOLERANCES = (25, 40, 50)
SIGMA = np.array([.008, .018, .008])
SEEDS = tuple(range(485, 495))
TASKS = REACHES + (("beyond_z_limit", (0., 0., .14), (0., 0., .28)),)
MAIN = (("C1", "basic", False, False), ("C2", "full", False, False),
        ("C3", "basic", True, True), ("C4", "full", True, True))
MAPPING = tuple((stage, stage, False, False) for stage in ("basic", "gains", "relative", "full"))
CONTROL = (("neither", "full", False, False), ("filter", "full", True, False),
           ("rate", "full", False, True), ("both", "full", True, True))


def trial(robot, experiment, protocol, task, layout, world_offset, feature_offset,
          level, seed, variant, mapping, smoothing, rate_limiting, step=False):
    robot.reset()
    sides = [side for side in SIDES if layout in (side.lower(), "both")]
    arms = [robot.arms[side] for side in sides]
    sites = [arm.site for arm in arms]
    robot.calibrate({side: (np.zeros(3), .7) for side in sides})
    anchors = np.array([arm.anchor for arm in arms])
    initial = robot.data.site_xpos[sites].copy()
    mirror = np.array([[1 if side == "Left" else -1, 1, 1] for side in sides])
    offsets = mirror * world_offset
    targets = initial + offsets
    gains = np.full(3, .55) if mapping == "basic" else np.array([.55, .28, .55])
    endpoint = (targets - anchors) / gains if protocol == "matched_intention" else mirror * feature_offset
    nominal = np.array([robot.mapped_goal(side, anchor, u, mapping)
                        for side, anchor, u in zip(sides, anchors, endpoint)])
    nominal_gap = np.linalg.norm(nominal - targets, axis=1)
    ramp = np.ones(FRAMES) if step else np.minimum(np.arange(1, FRAMES + 1) / 24, 1.)
    trace = ramp[:, None, None] * endpoint
    if level:
        all_noise = np.random.default_rng(seed).normal(0, SIGMA * level, (FRAMES, 2, 3))
        trace += all_noise[:, [SIDES.index(side) for side in sides], :]
    positions = np.empty_like(trace)
    max_bound_joints = 0
    last_goals = None
    for index, points in enumerate(trace):
        last_goals = []
        bound_joints = 0
        for side, arm, point in zip(sides, arms, points):
            goal = robot.mapped_goal(side, arm.anchor, point, mapping)
            robot.apply_goal(arm, goal, DT, smoothing=smoothing, rate_limiting=rate_limiting)
            last_goals.append(goal)
            ctrl = robot.data.ctrl[arm.actuators]
            if not (np.isfinite(ctrl).all() and np.all(ctrl >= arm.low - 1e-10)
                    and np.all(ctrl <= arm.high + 1e-10)):
                raise RuntimeError(f"Invalid joint command: {experiment}/{variant}/{task}/{layout}")
            bound_joints += int(np.sum(np.isclose(ctrl, arm.low, atol=1e-6, rtol=0)
                                       | np.isclose(ctrl, arm.high, atol=1e-6, rtol=0)))
        max_bound_joints = max(max_bound_joints, bound_joints)
        robot.step(DT)
        positions[index] = robot.data.site_xpos[sites]
    errors = np.linalg.norm(positions - targets, axis=2) * 1000
    if not np.isfinite(errors).all():
        raise RuntimeError(f"Invalid site positions: {experiment}/{variant}/{task}/{layout}")
    projection = np.sum((positions - initial) * (
        offsets / np.linalg.norm(offsets, axis=1, keepdims=True)), axis=2)
    hold = positions[-60:]
    jitter = np.sqrt(np.mean(np.sum((hold - hold.mean(axis=0))**2, axis=2), axis=0))
    path = np.linalg.norm(np.diff(np.concatenate([initial[None], positions[:24]]), axis=0), axis=2)
    chord = np.linalg.norm(positions[23] - initial, axis=1)
    valid_chord = chord > .001
    path_ratio = max(path[:, valid_chord].sum(axis=0) / chord[valid_chord]) if valid_chord.any() else None
    row = {
        "source": "scripted_simulation", "experiment": experiment, "protocol": protocol,
        "task": task, "stress": int(task in ("workspace_edge", "beyond_z_limit")),
        "layout": layout, "noise_scale": level, "seed": seed, "condition": variant,
        "mapping": mapping, "smoothing": int(smoothing), "rate_limit": int(rate_limiting),
        "exact_nominal_target": int(nominal_gap.max() < 1e-8),
        "nominal_target_gap_mm": round(float(nominal_gap.max()) * 1000, 5),
        "target_offset_xyz_m": ";".join(",".join(f"{v:.6f}" for v in vec) for vec in offsets),
        "hand_endpoint_xyz": ";".join(",".join(f"{v:.6f}" for v in vec) for vec in endpoint),
        "nominal_goal_offset_xyz_m": ";".join(",".join(f"{v:.6f}" for v in vec)
                                              for vec in nominal - initial),
        "final_error_mm": round(float(errors[-1].max()), 5),
        "final_actual_to_last_commanded_goal_mm": round(
            float(np.linalg.norm(positions[-1] - last_goals, axis=1).max()) * 1000, 5),
        "hold_rms_jitter_mm": round(float(jitter.max()) * 1000, 5),
        "early_path_to_chord": None if path_ratio is None else round(float(path_ratio), 5),
        "peak_joints_at_bound": max_bound_joints,
    }
    for threshold in TOLERANCES:
        within = (errors <= threshold).all(axis=1)
        crossings = np.flatnonzero(np.convolve(within, np.ones(DWELL_SAMPLES, dtype=int),
                                               mode="valid") == DWELL_SAMPLES)
        row[f"success_{threshold}mm"] = int(bool(len(crossings)))
        row[f"completion_{threshold}mm_s"] = round(
            (crossings[0] + DWELL_SAMPLES) * DT, 5) if len(crossings) else None
    for threshold_mm in (2, 5, 10):
        indices = [np.flatnonzero(signal >= threshold_mm / 1000) for signal in projection.T]
        delay = (max(times[0] for times in indices) + 1) * DT if all(len(times) for times in indices) else None
        row[f"onset_{threshold_mm}mm_ms"] = round(delay * 1000, 5) if delay is not None else None
    return row


def run():
    robot = Teleoperation()
    profiles = [(0, None)] + [(level, seed) for level in (1, 2) for seed in SEEDS]
    for protocol in ("identical_input", "matched_intention"):
        for task, offset, features in TASKS:
            for layout in ("left", "right", "both"):
                for level, seed in profiles:
                    for spec in MAIN:
                        yield trial(robot, "primary", protocol, task, layout, offset, features,
                                    level, seed, *spec)
    for task, offset, features in TASKS:
        for spec in MAPPING:
            yield trial(robot, "mapping_components", "identical_input", task, "both",
                        offset, features, 0, None, *spec)
    for task, offset, features in TASKS[:3]:
        for level, seed in [(0, None)] + [(1, seed) for seed in SEEDS]:
            for spec in CONTROL:
                yield trial(robot, "control_components", "matched_intention", task, "both",
                            offset, features, level, seed, *spec)
        for spec in CONTROL:
            yield trial(robot, "step_onset", "matched_intention", task, "both",
                        offset, features, 0, None, *spec, step=True)


def analyze(path, figure=None):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 2684:
        raise ValueError(f"Expected 2684 finished trials, found {len(rows)}")
    primary_keys = ("protocol", "task", "layout", "noise_scale", "seed")
    pairs = {}
    for row in rows:
        scores = [int(row[f"success_{tol}mm"]) for tol in TOLERANCES]
        if scores != sorted(scores):
            raise ValueError("Success at a tighter tolerance must imply success at a looser one")
        if row["experiment"] == "primary":
            key = tuple(row[field] for field in primary_keys)
            conditions_at_key = pairs.setdefault(key, set())
            if row["condition"] in conditions_at_key:
                raise ValueError(f"Duplicate controller trial for {key}")
            conditions_at_key.add(row["condition"])
            if row["protocol"] == "matched_intention" and row["stress"] == "0" and row[
                "exact_nominal_target"
            ] != "1":
                raise ValueError(f"Common target is clipped for {key}")
    if len(pairs) != 630 or any(variants != {spec[0] for spec in MAIN} for variants in pairs.values()):
        raise ValueError("Primary runs do not form the expected complete matched groups")

    def group(experiment, **filters):
        return [r for r in rows if r["experiment"] == experiment
                and all(r[key] == str(value) for key, value in filters.items())]

    def values(group_rows, field):
        return [float(r[field]) for r in group_rows if r[field]]

    def med(group_rows, field):
        return median(values(group_rows, field))

    def rate(group_rows, tolerance):
        return 100 * sum(values(group_rows, f"success_{tolerance}mm")) / len(group_rows)

    conditions = [spec[0] for spec in MAIN]
    tasks = [task[0] for task in TASKS]
    for protocol in ("identical_input", "matched_intention"):
        print(f"\n{protocol}: standard noise, common workspace")
        groups = {}
        for condition in conditions:
            complete = group("primary", protocol=protocol, condition=condition, noise_scale=1)
            common = [r for r in complete if r["stress"] == "0"]
            groups[condition] = common
            per_seed = [[r for r in common if r["seed"] == str(seed)] for seed in SEEDS]
            jitter = [med(seed_rows, "hold_rms_jitter_mm") for seed_rows in per_seed]
            delay = [med(seed_rows, "onset_5mm_ms") for seed_rows in per_seed]
            print(condition, "success %", [round(rate(common, t), 1) for t in TOLERANCES],
                  "error", round(med(common, "final_error_mm"), 2),
                  "jitter", round(med(common, "hold_rms_jitter_mm"), 2),
                  "delay", round(med(common, "onset_5mm_ms"), 1),
                  "seed median jitter range", tuple(round(x, 3) for x in (min(jitter), max(jitter))),
                  "seed median delay range", (min(delay), max(delay)))
            for task in tasks:
                selected = [r for r in complete if r["task"] == task]
                print(" ", task, "error", round(med(selected, "final_error_mm"), 2),
                      "success %", [round(rate(selected, t), 1) for t in TOLERANCES])
            print("  layout error", [round(med([r for r in common if r["layout"] == layout],
                                                 "final_error_mm"), 2)
                                      for layout in ("left", "right", "both")])
        for low, high in (("C1", "C2"), ("C3", "C4"), ("C1", "C3"), ("C2", "C4")):
            keys = ("task", "layout", "seed")
            before = {tuple(r[k] for k in keys): r for r in groups[low]}
            after = {tuple(r[k] for k in keys): r for r in groups[high]}
            assert before.keys() == after.keys()
            fields = ("final_error_mm", "hold_rms_jitter_mm", "onset_5mm_ms")
            print(f"  paired {high}-{low}", [
                round(median(float(after[key][field]) - float(before[key][field])
                             for key in before if after[key][field] and before[key][field]), 3)
                for field in fields
            ])
            for field in fields:
                seed_medians = []
                for seed in SEEDS:
                    differences = [float(after[key][field]) - float(before[key][field])
                                   for key in before if key[-1] == str(seed)
                                   and after[key][field] and before[key][field]]
                    if differences:
                        seed_medians.append(median(differences))
                print("    ", field, "paired seed-median range:",
                      tuple(round(bound, 3) for bound in (min(seed_medians), max(seed_medians))))

    for experiment, specs, level in (("control_components", CONTROL, 1), ("step_onset", CONTROL, 0)):
        print(f"\n{experiment}")
        for variant, *_ in specs:
            selection = group(experiment, condition=variant, noise_scale=level)
            fields = ("final_error_mm", "hold_rms_jitter_mm", "early_path_to_chord",
                      "onset_2mm_ms", "onset_5mm_ms", "onset_10mm_ms")
            print(variant, *(round(med(selection, field), 3) for field in fields),
                  "25 mm success %", round(rate(selection, 25), 1))

    for variant, *_ in MAPPING:
        edge = group("mapping_components", condition=variant, task="workspace_edge")[0]
        print("edge mapping", variant, edge["nominal_target_gap_mm"], edge["final_error_mm"],
              edge["final_actual_to_last_commanded_goal_mm"], edge["peak_joints_at_bound"])

    if figure is None:
        return
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    colors = ("#426585", "#087c73", "#bc661e", "#7751a4")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(4, 2, figsize=(13, 14), layout="constrained")
    axes = axes.ravel()
    names = ["Vertical", "Diagonal", "Depth", "Edge", "Beyond Z"]
    for index, (condition, color) in enumerate(zip(conditions, colors)):
        kw = dict(marker="o", color=color, label=condition)
        same = group("primary", protocol="identical_input", condition=condition, noise_scale=1)
        matched = group("primary", protocol="matched_intention", condition=condition, noise_scale=1)
        axes[0].plot(names, [med([r for r in same if r["task"] == task], "final_error_mm")
                             for task in tasks], **kw)
        axes[1].plot(names, [med([r for r in matched if r["task"] == task], "final_error_mm")
                             for task in tasks], **kw)
        axes[2].plot(names, [rate([r for r in matched if r["task"] == task], 25)
                             for task in tasks], **kw)
        common = [r for r in matched if r["stress"] == "0"]
        high_noise = group("primary", protocol="matched_intention", condition=condition, noise_scale=2)
        axes[3].plot(TOLERANCES, [rate(high_noise, t) for t in TOLERANCES], **kw)
        axes[4].scatter(med(common, "onset_5mm_ms"), med(common, "hold_rms_jitter_mm"),
                        color=color, label=condition)
        axes[4].annotate(condition, (med(common, "onset_5mm_ms"), med(common, "hold_rms_jitter_mm")),
                         xytext=(5, 4), textcoords="offset points")
        center, lo, hi = [], [], []
        for level in (0, 1, 2):
            selected = group("primary", protocol="matched_intention", condition=condition, noise_scale=level)
            selected = [r for r in selected if r["stress"] == "0"]
            seed_values = [med([r for r in selected if r["seed"] == seed], "hold_rms_jitter_mm")
                           for seed in sorted({r["seed"] for r in selected})]
            center.append(median(seed_values))
            lo.append(min(seed_values))
            hi.append(max(seed_values))
        axes[5].plot((0, 1, 2), center, **kw)
        axes[5].fill_between((0, 1, 2), lo, hi, color=color, alpha=.14)
    components = [group("mapping_components", task="workspace_edge", condition=spec[0])[0]
                  for spec in MAPPING]
    ticks = np.arange(4)
    axes[6].bar(ticks - .18, values(components, "nominal_target_gap_mm"), width=.36,
                color="#798ea3", label="Nominal goal gap")
    axes[6].bar(ticks + .18, values(components, "final_error_mm"), width=.36,
                color="#087c73", label="Actual final error")
    axes[6].set_xticks(ticks, ("Fixed", "Gains", "+Relative", "+Workspace"))
    for spec, color in zip(CONTROL, colors):
        variant = spec[0]
        selected = group("control_components", noise_scale=1, condition=variant)
        x, y = med(selected, "onset_5mm_ms"), med(selected, "hold_rms_jitter_mm")
        axes[7].scatter(x, y, color=color)
        axes[7].annotate(variant, (x, y), xytext=(5, 4), textcoords="offset points")
    panels = (
        ("A  Identical-input accuracy", "", "Median final error (mm)"),
        ("B  Matched-intention accuracy", "", "Median final error (mm)"),
        ("C  Matched-intention success at 25 mm", "", "Success (%)"),
        ("D  Threshold sensitivity (all tasks, 2× noise)", "Tolerance (mm)", "Success (%)"),
        ("E  Matched-intention trade-off", "Median 5 mm onset (ms)", "Median hold jitter (mm)"),
        ("F  Noise robustness across seeds", "Input noise multiplier", "Median hold jitter (mm)"),
        ("G  Mapping components at the edge", "", "Distance to target (mm)"),
        ("H  Control components", "Median 5 mm onset (ms)", "Median hold jitter (mm)"),
    )
    for axis, (title, x, y) in zip(axes, panels):
        axis.set(title=title, xlabel=x, ylabel=y)
        axis.grid(axis="y", alpha=.22)
        axis.margins(x=.16)
    axes[0].legend(ncol=4, frameon=False)
    axes[2].set_ylim(-3, 105)
    axes[3].set_ylim(-3, 105)
    axes[3].set_xticks(TOLERANCES)
    axes[5].set_xticks((0, 1, 2))
    axes[6].legend(frameon=False)
    fig.suptitle("ALOHA mapping and control ablation  |  Scripted MuJoCo trials", fontsize=17)
    fig.savefig(figure, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--analyze", action="store_true", help="Summarize a completed trial CSV")
    parser.add_argument("--figure", type=Path, help="Save one multi-panel figure with --analyze")
    args = parser.parse_args()
    if args.analyze:
        analyze(args.output, args.figure)
        return
    with args.output.open("x", newline="", encoding="utf-8") as output:
        rows = iter(run())
        first = next(rows)
        writer = csv.DictWriter(output, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        for number, row in enumerate(rows, 2):
            writer.writerow(row)
            if number % 120 == 0:
                output.flush()
                print(f"{number} simulated trials", flush=True)
    print(f"Wrote {number} trials to {args.output}")


if __name__ == "__main__":
    main()
