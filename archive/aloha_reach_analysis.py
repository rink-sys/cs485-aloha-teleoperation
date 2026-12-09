"""Analyze logged operator reaches using participant-level descriptive summaries."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from aloha_reach_study import MAX_GAP, SIDES


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def key(row):
    return row["participant"], row["trial"]


def trial_metrics(trial, frames):
    time = np.array([float(row["elapsed_s"]) for row in frames])
    intervals = np.diff(time)
    dt = time[-1] - time[0]
    out = dict(trial)
    out["sample_gaps"] = int(np.sum(intervals > MAX_GAP))
    for side in map(str.lower, SIDES):
        pos = np.array([[float(row[f"{side}_{axis}_m"]) for axis in "xyz"] for row in frames])
        detected = np.array([int(row[f"{side}_detected"]) for row in frames], dtype=bool)
        active = np.array([int(row[f"{side}_active"]) for row in frames], dtype=bool)
        out[f"{side}_coverage"] = float(detected.mean())
        out[f"{side}_interruptions"] = int(np.sum(detected[:-1] & ~detected[1:]))
        out[f"{side}_missing_observed_s"] = float(intervals[~detected[:-1] &
                                                            (intervals <= MAX_GAP)].sum())
        out[f"{side}_updates_hz"] = float(active[1:].sum() / dt) if dt else None
        out[f"{side}_peak_displacement_m"] = float(np.linalg.norm(pos - pos[0], axis=1).max())
        errors = [float(row[f"{side}_error_m"]) for row in frames if row[f"{side}_error_m"]]
        if not errors:
            continue
        out[f"{side}_final_error_m"] = errors[-1]
        out[f"{side}_minimum_error_m"] = min(errors)
        out[f"{side}_median_error_m"] = median(errors)
        out[f"{side}_path_m"] = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
        target = np.array([float(frames[0][f"{side}_target_{axis}_m"]) for axis in "xyz"])
        direction = target - pos[0]
        out[f"{side}_overshoot_m"] = max(0., float(((pos - target) @ (
            direction / np.linalg.norm(direction))).max())) if np.any(direction) else None
    if trial["outcome"] == "timeout":
        monitored = [s for s in ("left", "right") if trial["condition"] in (s, "both")]
        threshold = float(trial["tolerance_m"])
        if any(out[f"{s}_coverage"] < 1 for s in monitored):
            out["failure_category"] = "timeout_with_tracking_loss"
        elif any(out.get(f"{s}_minimum_error_m", float("inf")) > threshold for s in monitored):
            out["failure_category"] = "target_never_entered"
        else:
            out["failure_category"] = "simultaneous_dwell_not_met"
    elif trial["outcome"] != "success":
        out["failure_category"] = trial["outcome"]
    return out


def report(paths):
    outcomes = []
    seen = set()
    for path in paths:
        samples = defaultdict(list)
        for row in read(path / "frames.csv"):
            samples[key(row)].append(row)
        for trial in read(path / "trials.csv"):
            if trial["session_type"] != "measured":
                continue
            if key(trial) in seen:
                raise ValueError(f"Duplicate measured trial {key(trial)}")
            seen.add(key(trial))
            frames = samples.get(key(trial))
            if not frames:
                raise ValueError(f"Missing frames for {key(trial)}")
            outcomes.append(trial_metrics(trial, frames))
    if not outcomes:
        raise ValueError("No measured operator trials found.")
    groups = defaultdict(list)
    for trial in outcomes:
        groups[trial["participant"], trial["condition"]].append(trial)
    summaries = []
    for (participant, condition), group in sorted(groups.items()):
        eligible = [row for row in group if row["outcome"] in ("success", "timeout")]
        times = [float(row["completion_s"]) for row in eligible if row["completion_s"]]
        summary = {"participant": participant, "condition": condition, "attempts": len(group),
                   "eligible": len(eligible), "successes": len(times),
                   "success_rate": len(times) / len(eligible) if eligible else None,
                   "median_success_time_s": median(times) if times else None}
        for side in map(str.lower, SIDES):
            for field in ("final_error_m", "coverage", "interruptions", "updates_hz", "overshoot_m"):
                column = f"{side}_{field}"
                values = [row[column] for row in eligible if row.get(column) is not None]
                summary[f"median_{column}"] = median(values) if values else None
        summaries.append(summary)
    conditions = {}
    for condition in ("left", "right", "both"):
        group = [row for row in summaries if row["condition"] == condition]
        conditions[condition] = {"participants": len(group),
                                 "attempts": sum(row["attempts"] for row in group),
                                 "eligible": sum(row["eligible"] for row in group),
                                 "successes": sum(row["successes"] for row in group)}
        if group:
            for field in group[0]:
                if field == "success_rate" or field.startswith("median_"):
                    values = [row[field] for row in group if row[field] is not None]
                    conditions[condition][f"participant_median_{field}"] = median(values) if values else None
    paired = []
    for side in ("left", "right"):
        for participant in sorted({row["participant"] for row in summaries}):
            single = next((row for row in summaries if row["participant"] == participant
                           and row["condition"] == side), None)
            dual = next((row for row in summaries if row["participant"] == participant
                         and row["condition"] == "both"), None)
            if single and dual:
                delta = {}
                for field in ("median_success_time_s", f"median_{side}_final_error_m",
                              f"median_{side}_coverage"):
                    if single[field] is not None and dual[field] is not None:
                        delta[field] = dual[field] - single[field]
                paired.append({"participant": participant, "side": side, "dual_minus_single": delta})
    return {"source": "measured study sessions", "conditions": conditions,
            "participant_conditions": summaries, "paired_differences": paired, "trials": outcomes,
            "failure_counts": dict(Counter(row["failure_category"] for row in outcomes
                                           if "failure_category" in row))}


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    axes = axes.ravel()
    order = ("left", "right", "both")
    grouped = defaultdict(dict)
    for row in data["participant_conditions"]:
        grouped[row["participant"]][row["condition"]] = row
    panels = (("success_rate", "Success fraction", 1),
              ("median_success_time_s", "Median success time (s)", 1),
              ("median_left_final_error_m", "Left final error (cm)", 100),
              ("median_right_final_error_m", "Right final error (cm)", 100))
    for axis, (field, label, scale) in zip(axes, panels):
        for participant, entries in sorted(grouped.items()):
            values = [entries.get(condition, {}).get(field) for condition in order]
            values = [value * scale if value is not None else None for value in values]
            axis.plot(order, values, "o-", alpha=.75, label=participant)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylim(-.05, 1.05)
    axes[0].legend(title="Participant")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New report folder")
    args = parser.parse_args()
    try:
        data = report(args.sessions)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        plot(data, args.out / "participant_outcomes.png")
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
