#!/usr/bin/env bash
#SBATCH --job-name=engram-sweep
set -euo pipefail

if [[ -n ${ENGRAM_MODULES:-} ]]; then
    read -r -a modules_to_load <<< "$ENGRAM_MODULES"
    module load "${modules_to_load[@]}"
fi
cpus=${SLURM_CPUS_PER_TASK:-1}
srun --ntasks=1 --cpus-per-task="$cpus" --cpu-bind=cores \
    python3 cluster/sweep.py task "$1" "$SLURM_ARRAY_TASK_ID" --cpus "$cpus"
