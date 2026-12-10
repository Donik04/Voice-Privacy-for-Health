#!/bin/bash
# Submit ONE GPU job with exactly ONE GPU, and only when you have no other GPU job queued or running.
# Since 2026-12-01 the STATS 402 course has its own partition, and DKUCC asks for it to be used like this:
#     sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 ...
# (1 node, dkucc-core-gpu-dkurc-a-it09-26, 8 L20 GPUs shared by the class, 7-day time limit).
# This script adds exactly those options. From the repo root on the cluster:
#     FORCE_COMPUTE=true bash health/cluster/submit_gpu.sh health/anonymize/anon.sbatch configs/health/B4__*.yaml
#     bash health/cluster/submit_gpu.sh health/eval/eval.sbatch torgo_sentence
#     DRY=1 bash health/cluster/submit_gpu.sh ...        # print the sbatch command only
# Settings: GPU_PART (default course_stats402), GPU_QOS (default qos_course_stats402 on that partition,
#           none elsewhere; empty = none), GPU_ACCOUNT (default none; e.g. courses for teaching-gpu),
#           CPUS (8), MEM (48G), GPU_TIME (sbatch file's own limit when unset),
#           GPU_TYPE=<model> picks the GPU model (unset = any),
#           AFTER=<jobid> queues behind that job instead of refusing (adds --dependency=afterany:<jobid>).
# The one-job rule is kept on purpose: the 8 course GPUs are shared by the whole class.
# Environment variables (FORCE_COMPUTE, STEPS, SYSTEMS, ...) are passed on to the job as usual.
set -e
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: bash health/cluster/submit_gpu.sh <file.sbatch> [args...]"; exit 1; }
part=${GPU_PART:-course_stats402}
if [ "$part" = course_stats402 ]; then qos=${GPU_QOS-qos_course_stats402}; else qos=${GPU_QOS-}; fi
acct=${GPU_ACCOUNT-}
[ "$part" = teaching-gpu ] && [ -z "$acct" ] && acct=courses

# every job of yours that holds or asks for a GPU, or sits in the GPU partition
busy=$(squeue -h -u "$USER" -t PENDING,RUNNING,CONFIGURING,SUSPENDED -o "%i|%P|%j|%T|%b" 2>/dev/null |
       awk -F'|' -v p="$part" '$2 == p || tolower($5) ~ /gpu/')
if [ -n "$busy" ] && [ -z "$AFTER" ]; then
  echo "NOT submitted: you already have a GPU job (only 1 at a time):"
  printf '%s\n' "$busy" | awk -F'|' '{printf "  %-9s %-16s %-40s %-10s %s\n", $1, $2, $3, $4, $5}'
  echo "wait for it to finish, or cancel it with: scancel <jobid>"
  exit 1
fi

cmd=(sbatch -p "$part")
[ -n "$qos" ] && cmd+=(--qos="$qos")
cmd+=(--gres=gpu:${GPU_TYPE:+$GPU_TYPE:}1 --cpus-per-task="${CPUS:-8}" --mem="${MEM:-48G}")
[ -n "$acct" ] && cmd+=(-A "$acct")
[ -n "$GPU_TIME" ] && cmd+=(--time="$GPU_TIME")
[ -n "$AFTER" ] && cmd+=(--dependency=afterany:"$AFTER")
cmd+=("$@")
if [ -n "$DRY" ]; then echo "${cmd[*]}"; exit 0; fi
"${cmd[@]}"
