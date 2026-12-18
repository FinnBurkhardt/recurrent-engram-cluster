"""Plot M7 timescale maps from collected results and a sequential summary."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("local", "pooled"), default="local")
    args = parser.parse_args()
    conditions = json.loads((args.collected/"plan.json").read_text())["conditions"]
    summaries = {(r["condition"], r["seed"], r["placement"]): r for r in rows(args.summary)
                 if r["mode"] == args.mode and r["group"] == "shared"}
    metrics = ["Exactly one branch above threshold (%)",
               "Pulse winner reversals (%)",
               "Recovered structural separation above shuffle",
               "Recovered opposite winners above shuffle (pp)",
               "Recovered partial-cue recall (Hz)",
               "Recovered within / across contact density"]
    results = {}
    for c in conditions:
        name = c["name"]
        totals = defaultdict(lambda: np.zeros(4))
        for r in rows(args.collected/name/"trace.csv"):
            if r["mode"] == args.mode:
                totals[r["seed"]] += [int(r[k]) for k in
                    ("one_plateau", "plateau_samples", "reversals", "comparable_winners")]
        density = {r["seed"]: float(r["density_ratio"]) for r in rows(args.collected/name/"runs.csv")
                   if r["mode"] == args.mode and r["stage"] == "recovered"}
        replicates = []
        for seed, (one, samples, reversed_, comparable) in totals.items():
            balanced = summaries[name, seed, "equalized"]
            shuffled = summaries[name, seed, "equalized_shuffle"]
            def contrast(field):
                return float(balanced[field])-float(shuffled[field])
            replicates.append((100*one/samples if samples else np.nan,
                               100*reversed_/comparable if comparable else np.nan,
                               contrast("structural_separation_recovered"),
                               100*contrast("opposite_recovered"),
                               np.mean([float(summaries[name, seed, "original"][f"recall_{cue}_recovered_hz"])
                                        for cue in "AB"]), density[seed]))
        key = c["protocol"], c["branch_competition"], c["spine_gain"], c["pulse_s"]
        results[key] = np.nanmean(replicates, axis=0)
    gains = sorted({key[2] for key in results})
    durations = sorted({key[3] for key in results})
    protocols = ["alternating_matched", "sequential"]
    competition = sorted({key[1] for key in results})
    missing = np.full(len(metrics), np.nan)
    with PdfPages(args.output) as pdf:
        for index, title in enumerate(metrics):
            fig, axes = plt.subplots(2, len(competition), squeeze=False,
                                     figsize=(4.8*len(competition), 7), layout="constrained")
            values = np.array(list(results.values()))[:, index]
            limits = {}
            if index in (2, 3):
                extent = max(.001, np.nanmax(abs(values)))
                limits = dict(vmin=-extent, vmax=extent, cmap="RdBu_r")
            elif index in (0, 1):
                limits = dict(vmin=0, vmax=100)
            else:
                limits = dict(vmin=np.nanmin(values), vmax=np.nanmax(values))
            for i, protocol in enumerate(protocols):
                for j, g in enumerate(competition):
                    ax = axes[i, j]
                    matrix = [[results.get((protocol,g,gain,duration), missing)[index]
                               for duration in durations] for gain in gains]
                    im = ax.imshow(matrix, origin="lower", aspect="auto", **limits)
                    ax.set(xticks=range(len(durations)), xticklabels=durations,
                           yticks=range(len(gains)), yticklabels=gains,
                           xlabel="Pulse duration (s)", ylabel="Spine gain",
                           title=f"{protocol.split('_')[0].title()} · competition {g:g}")
            fig.colorbar(im, ax=axes)
            fig.suptitle(f"{title} · {args.mode} calcium")
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
