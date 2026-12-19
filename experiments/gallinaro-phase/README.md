# Gallinaro-style dendritic phase sweep

From this directory on the Slurm login node, compile, submit, and monitor the array.

```sh
g++ -O3 -ffp-contract=off -std=c++17 -fopenmp gallinaro_phase.cpp -o gallinaro_phase
sbatch gallinaro_phase.sbatch
squeue --me
```

The array compares a fixed calcium timescale with a protocol that uses 1 s during stimulation and switches during recovery. It sweeps eight thresholds and eight timescales from mixed branch assignments at λ = 1. Each of the 128 tasks runs 32 matched seeds with both cue orders across 20 A/B pairs.

Once all tasks finish, generate the phase diagram and per-checkpoint summary. The plotting script requires NumPy and Matplotlib.

```sh
python3 plot_gallinaro_phase.py results/experiment4
```

Use a new PHASE_RUN directory for an independent rerun. Completed task directories are protected from overwrite. A failed array index can be resubmitted with sbatch --array=INDEX gallinaro_phase.sbatch.
