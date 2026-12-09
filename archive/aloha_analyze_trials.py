"""Score marked ALOHA operator trials and summarize capture timing."""

import argparse
import csv
import json
from pathlib import Path


TRIALS = (
    "hold", "left_up", "right_up", "bilateral", "left_close",
    "left_open", "right_close", "right_open", "left_occlude", "right_occlude",
)
AXES = ("x_m", "y_m", "z_m")


def number(row, key):
    return float(row[key]) if row[key] else None


def position(row, side):
    return [float(row[f"{side}_{axis}"]) for axis in AXES]


def distance(first, second, side):
    return sum((x - y) ** 2 for x, y in zip(position(first, side), position(second, side))) ** 0.5


def quantile(values, q):
    ordered = sorted(values)
    index = q * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def score(condition, baseline, rows):
    first_time = float(rows[0]["elapsed_s"])
    elapsed = [float(row["elapsed_s"]) - first_time for row in rows]
    if any(row["event"] in {"pause", "resume", "reset", "calibrate", "calibration_requested"}
           or row["paused"] == "1" for row in rows):
        return {"condition": condition, "valid": False, "reason": "control state changed mid-trial"}
    if elapsed[-1] < (9.5 if condition == "hold" else 1.9):
        return {"condition": condition, "valid": False, "reason": "trial window too short"}
    window = [row for row, t in zip(rows, elapsed) if t <= (10 if condition == "hold" else 2)]
    peak = {side: max(distance(baseline, row, side) for row in window)
            for side in ("left", "right")}
    coverage = {side: sum(row[f"{side}_detected"] == "1" for row in window) / len(window)
                for side in ("left", "right")}
    result = {"condition": condition, "valid": True,
              "peak_site_drift_mm": {side: round(value * 1000, 2) for side, value in peak.items()},
              "detection_fraction": coverage,
              "both_detected_fraction": sum(row["left_detected"] == row["right_detected"] == "1"
                                            for row in window) / len(window),
              "active_updates_hz": {
                  side: round(sum(row[f"{side}_active"] == "1" for row in window[1:]) /
                              (float(window[-1]["elapsed_s"]) - first_time), 2)
                  for side in ("left", "right")
              }}
    if condition == "hold":
        result["pass"] = max(peak.values()) <= 0.005 and min(coverage.values()) >= 0.95
        return result

    side = "left" if condition.startswith("left") else "right"
    other = "right" if side == "left" else "left"
    if condition.endswith("occlude"):
        missing = [i for i, row in enumerate(window) if row[f"{side}_detected"] == "0"]
        missing_seconds = 0.0
        for index in missing:
            if index + 1 < len(window):
                missing_seconds += elapsed[index + 1] - elapsed[index]
        result["missing_seconds"] = round(missing_seconds, 3)
        result["pass"] = (missing_seconds >= 0.75 and peak[side] <= 0.005
                          and coverage[other] >= 0.90
                          and not any(window[i][f"{side}_active"] == "1" for i in missing))
    elif condition.endswith(("close", "open")):
        field = f"{side}_finger_travel_m"
        direction = -1 if condition.endswith("close") else 1
        changes = [direction * (float(row[field]) - float(baseline[field])) for row in window]
        opposite_field = f"{other}_finger_travel_m"
        other_change = max(abs(float(row[opposite_field]) - float(baseline[opposite_field]))
                           for row in window)
        result["finger_change_mm"] = round(max(changes) * 1000, 2)
        result["opposite_finger_change_mm"] = round(other_change * 1000, 2)
        result["pass"] = max(changes) >= 0.040 and other_change <= 0.005
    else:
        axes = [("left", 1), ("right", -1)] if condition == "bilateral" else [(side, 1)]
        success = False
        for row in window:
            if all(direction * (float(row[f"{s}_z_m"]) - float(baseline[f"{s}_z_m"])) >= 0.020
                   for s, direction in axes):
                success = True
                break
        result["pass"] = success and (condition == "bilateral" or peak[other] <= 0.005)
        delays = {}
        for s, direction in axes:
            base_target = number(window[0], f"{s}_target_z_m")
            if base_target is None:
                continue
            target_time = next((t for row, t in zip(window, elapsed)
                                if (target := number(row, f"{s}_target_z_m")) is not None
                                and direction * (target - base_target) >= 0.010), None)
            response_time = next((t for row, t in zip(window, elapsed) if target_time is not None
                                  and t >= target_time and direction * (
                                      float(row[f"{s}_z_m"]) - float(baseline[f"{s}_z_m"])) >= 0.010),
                                 None)
            if response_time is not None:
                delays[s] = round((response_time - target_time) * 1000, 1)
        result["target_to_motion_ms"] = delays
    return result


def analyze(path, conditions):
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if len(rows) < 2:
        raise ValueError("The log must contain at least two frames.")
    elapsed = float(rows[-1]["elapsed_s"]) - float(rows[0]["elapsed_s"])
    if elapsed <= 0:
        raise ValueError("Frame timestamps must span positive time.")
    timings = [float(row["processing_ms"]) for row in rows]
    marks = [i for i, row in enumerate(rows) if row["event"] == "trial_mark"]
    report = {"log": path.name, "frames": len(rows), "capture_hz": round((len(rows) - 1) / elapsed, 2),
              "processing_p50_ms": round(quantile(timings, 0.5), 2),
              "processing_p95_ms": round(quantile(timings, 0.95), 2), "marks": len(marks)}
    if not conditions:
        return report
    if len(marks) != 2 * len(conditions):
        raise ValueError(f"Expected {2 * len(conditions)} start/end marks, found {len(marks)}.")
    if not rows[0]["left_z_m"] or not rows[0]["right_z_m"]:
        raise ValueError("Use a full simulation log to score movement trials.")
    attempts = []
    for index, condition in enumerate(conditions):
        start, end = marks[2 * index:2 * index + 2]
        attempts.append(score(condition, rows[max(0, start - 1)], rows[start:end + 1]))
    report["trials"] = attempts
    report["valid_trials"] = sum(trial["valid"] for trial in attempts)
    report["passed_trials"] = sum(trial.get("pass", False) for trial in attempts)
    report["by_condition"] = {
        condition: {
            "attempts": sum(trial["condition"] == condition for trial in attempts),
            "valid": sum(trial["condition"] == condition and trial["valid"] for trial in attempts),
            "passed": sum(trial["condition"] == condition and trial.get("pass", False)
                          for trial in attempts),
        }
        for condition in dict.fromkeys(conditions)
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--trials", nargs="+", choices=TRIALS,
                        help="Trial names in mark order, including repeated attempts")
    parser.add_argument("--output", type=Path, help="Save the JSON report to a new file")
    args = parser.parse_args()
    try:
        report = json.dumps(analyze(args.log, args.trials), indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report + "\n")
        print(report)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
