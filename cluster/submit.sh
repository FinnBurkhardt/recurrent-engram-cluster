#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
    printf 'Usage: %s RUN_DIRECTORY [Slurm account and partition options]\n' "$0" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run=$(cd -- "$1" && pwd)
shift
cd -- "$root"
count=$(python3 cluster/sweep.py count "$run")
if (( count < 1 )); then
    printf 'The run plan has no tasks.\n' >&2
    exit 2
fi
mkdir -p -- "$run/logs"
build_job=$(sbatch --parsable "$@" --ntasks=1 --cpus-per-task=1 \
    --time="${ENGRAM_BUILD_TIME:-00:20:00}" --mem="${ENGRAM_BUILD_MEMORY:-4G}" \
    --output="$run/logs/build-%j.out" cluster/build.sbatch "$run")
printf 'Build job %s\n' "$build_job"
array_job=$(sbatch --parsable "$@" --ntasks=1 --cpus-per-task="${ENGRAM_CPUS:-4}" \
    --time="${ENGRAM_TIME:-00:45:00}" --mem="${ENGRAM_MEMORY:-4G}" \
    --output="$run/logs/run-%A_%a.out" --dependency="afterok:${build_job%%;*}" \
    --array="0-$((count-1))%${ENGRAM_MAX_IN_FLIGHT:-12}" cluster/array.sbatch "$run")
printf 'Array job %s\n' "$array_job"
