#!/usr/bin/env bash
#SBATCH --job-name=gallinaro-phase
#SBATCH --array=0-127%16
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
root="$PWD"
task="${SLURM_ARRAY_TASK_ID:?}"
run="${PHASE_RUN:-$root/results/experiment4}"
mkdir -p "$run"
destination="$run/$task"
[[ ! -e "$destination" ]]
stage="$(mktemp -d "$run/.task-$task-XXXXXX")"
cd "$stage"
"$root/gallinaro_phase" "$task" "${PHASE_SEEDS:-32}" "${PHASE_PAIRS:-20}"
mv -T "$stage" "$destination"
