#!/usr/bin/env bash
#SBATCH --job-name=engram-build
set -euo pipefail

if [[ -n ${ENGRAM_MODULES:-} ]]; then
    read -r -a modules_to_load <<< "$ENGRAM_MODULES"
    module load "${modules_to_load[@]}"
fi
srun --ntasks=1 --cpus-per-task=1 python3 cluster/sweep.py build "$1"
