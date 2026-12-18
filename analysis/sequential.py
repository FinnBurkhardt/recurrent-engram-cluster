#!/usr/bin/env python3
"""Summarize branch identities and memory interference per simulation seed."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys


PLACEMENTS = {
    "original": "",
    "shuffled": "shuffle_",
    "equalized": "equalized_",
    "equalized_shuffle": "equalized_shuffle_",
}
GROUPS = {0: "A_only", 1: "B_only", 2: "background", 3: "shared"}
STRUCTURAL_PREFIX = {"original": "", "equalized": "balanced_",
                     "equalized_shuffle": "balanced_shuffle_"}
STAGES = ("baseline", "before_B", "after_B", "recovered")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def orientation(row, prefix, threshold):
    a, b = (float(row[f"{prefix}d_{cue}"]) for cue in ("A", "B"))
    if abs(a) <= threshold or abs(b) <= threshold or a*b >= 0:
        return 0
    return 1 if a > 0 else -1


def load_identities(path, threshold):
    cells = defaultdict(dict)
    for row in read_rows(path):
        key = (int(row["seed"]), row["mode"], int(row["neuron"]))
        cells[key][row["stage"]] = row

    metrics = defaultdict(lambda: [0]*7)
    structure = defaultdict(list)
    for (seed, mode, _), checkpoints in cells.items():
        group = GROUPS[int(checkpoints["baseline"]["group"])]
        for placement, prefix in PLACEMENTS.items():
            baseline, before_b, after_b, recovered = (
                orientation(checkpoints[stage], prefix, threshold) for stage in STAGES
            )
            counts = metrics[seed, mode, group, placement]
            counts[0] += 1
            counts[1] += bool(baseline)
            counts[2] += bool(before_b)
            counts[3] += bool(after_b)
            counts[4] += bool(recovered)
            counts[5] += not baseline and bool(after_b)
            counts[6] += not baseline and bool(after_b) and recovered == after_b
            structural_prefix = STRUCTURAL_PREFIX.get(placement)
            for stage in STAGES:
                row = checkpoints[stage]
                if structural_prefix is None or f"{structural_prefix}A1" not in row:
                    continue
                a1, a2, b1, b2 = (int(row[structural_prefix+field])
                                  for field in ("A1", "A2", "B1", "B2"))
                if a1+a2 and b1+b2:
                    structure[seed, mode, group, placement, stage].append(
                        abs(a1/(a1+a2)-b1/(b1+b2)))
    return metrics, structure


def paired_key(condition):
    # Match the entire experimental design other than treatment and name.
    return tuple(sorted((k, v) for k, v in condition.items() if k not in ("name", "protocol")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("--threshold", type=float, default=.001)
    args = parser.parse_args()
    if args.threshold < 0:
        parser.error("threshold must be nonnegative")
    conditions = json.loads((args.collected/"plan.json").read_text())["conditions"]
    conditions = [c for c in conditions if c["protocol"].startswith("sequential") or c["protocol"] == "alternating_matched"]
    summaries = {
        c["name"]: {(int(r["seed"]), r["mode"], r["stage"]): r
                    for r in read_rows(args.collected/c["name"]/"runs.csv")}
        for c in conditions
    }
    a_only = {paired_key(c): summaries[c["name"]] for c in conditions
              if c["protocol"] == "sequential_a_only"}
    writer = csv.writer(sys.stdout)
    writer.writerow(("condition", "protocol", "seed", "mode", "group", "placement", "neurons",
                     "opposite_baseline", "opposite_before_B", "opposite_after_B",
                     "opposite_recovered", "new_after_B", "new_persistent",
                     "recall_A_before_B_hz", "recall_A_after_B_hz", "recall_A_recovered_hz",
                     "recall_B_recovered_hz", "A_loss_after_B_hz", "A_loss_recovered_hz",
                     "A_loss_after_B_vs_a_only_hz", "A_loss_recovered_vs_a_only_hz",
                     "preferred_silencing_cost_A_hz", "preferred_silencing_cost_B_hz",
                     *(f"structural_separation_{stage}" for stage in STAGES),
                     "structural_neurons_recovered"))
    for c in conditions:
        summary = summaries[c["name"]]
        control = a_only.get(paired_key(c)) if c["protocol"] == "sequential" else None
        metrics, structure = load_identities(args.collected/c["name"]/"branch_probes.csv",
                                             args.threshold)
        for (seed, mode, group, placement), counts in sorted(metrics.items()):
            before, after, end = [summary[seed, mode, stage] for stage in STAGES[1:]]
            field = f"{PLACEMENTS[placement]}recall_A_hz"
            a_before, a_after, a_end = (float(r[field]) for r in (before, after, end))
            loss_after, loss_end = a_before-a_after, a_before-a_end
            excess = ("", "")
            if control is not None:
                cb, ca, ce = [float(control[seed, mode, stage][field]) for stage in STAGES[1:]]
                excess = (loss_after-(cb-ca), loss_end-(cb-ce))
            silencing = [end[f"preferred_silencing_cost_{cue}_hz"] if placement == "original" else ""
                         for cue in ("A", "B")]
            structural = [structure.get((seed, mode, group, placement, stage), []) for stage in STAGES]
            writer.writerow((c["name"], c["protocol"], seed, mode, group, placement, counts[0],
                             *(x/counts[0] for x in counts[1:]), a_before, a_after, a_end,
                             end[f"{PLACEMENTS[placement]}recall_B_hz"], loss_after, loss_end,
                             *excess, *silencing,
                             *(sum(v)/len(v) if v else "" for v in structural),
                             len(structural[-1]) if structural[-1] else ""))


if __name__ == "__main__":
    main()
