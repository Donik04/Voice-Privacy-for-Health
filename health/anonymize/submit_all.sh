#!/bin/bash
# Submit one Slurm job per generated config. McAdams goes to a CPU partition, everything else to GPU.
# From the repo root:
#     bash health/anonymize/submit_all.sh                     # all configs
#     bash health/anonymize/submit_all.sh 'BM1__*'            # a subset (several patterns allowed: 'B4__*' 'BM2__*')
#     DRY=1 bash health/anonymize/submit_all.sh               # print only
# GPU_PART defaults to the STATS 402 course partition, course_stats402, submitted with
# --qos=qos_course_stats402 as DKUCC requires (GPU_QOS overrides; GPU_ACCOUNT sets -A, default none).
# CPU_PART defaults to GPU_PART. GPU_TIME sets the GPU jobs' time limit (default 08:00:00).
# Skips configs that already finished (health/logs/done/<name>) or are queued/running. FORCE=1 resubmits.
# FORCE_COMPUTE=true also deletes the existing outputs and regenerates them (passed on to anon.sbatch):
#     FORCE=1 FORCE_COMPUTE=true GPU_PART=... bash health/anonymize/submit_all.sh 'B4__*'
# On course_stats402 and teaching-gpu the GPU configs are NOT submitted one job each: they all go
# into ONE health/anonymize/anon_multi.sbatch job on 1 GPU via health/tools/submit_gpu.sh, which refuses while you
# already have a GPU job. ONE_GPU_JOB=1 forces that mode on other partitions, ONE_GPU_JOB=0 turns it off.
set -e
cd "$(dirname "$0")/../.."
: "${GPU_PART:=course_stats402}"
if [ "$GPU_PART" = course_stats402 ]; then GPU_QOS=${GPU_QOS-qos_course_stats402}; fi
: "${CPU_PART:=$GPU_PART}"
[ $# -gt 0 ] || set -- '*'
mkdir -p health/logs
one=${ONE_GPU_JOB:-$(case $GPU_PART in teaching-gpu|course_stats402) echo 1;; *) echo 0;; esac)}
bundle=()

for pattern in "$@"; do
for cfg in configs/health/${pattern}.yaml; do
  [ -e "$cfg" ] || { echo "no configs match configs/health/${pattern}.yaml"; exit 1; }
  name=$(basename "$cfg" .yaml)
  if [ -z "$FORCE" ]; then
    if [ -e "health/logs/done/$name" ]; then echo "skip $name (finished)"; continue; fi
    # jobs just cancelled linger as COMPLETING for a while: they must not count as queued
    if command -v squeue >/dev/null && [ -n "$(squeue -h -u "$USER" -n "$name" \
         -t PENDING,RUNNING,CONFIGURING,SUSPENDED -o %i 2>/dev/null)" ]; then
      echo "skip $name (already queued/running)"; continue
    fi
  fi
  if [ "$one" = 1 ] && { [[ $name != mcadams* ]] || [ "$CPU_PART" = "$GPU_PART" ]; }; then
    bundle+=("$cfg"); continue
  fi
  if [[ $name == mcadams* ]]; then
    opts=(-p "$CPU_PART" --time=08:00:00)
    [ "$CPU_PART" = "$GPU_PART" ] && [ -n "$GPU_QOS" ] && opts+=(--qos="$GPU_QOS")
  else
    # a short time limit lets the scheduler backfill the job into gaps (24 h requests wait for days)
    opts=(-p "$GPU_PART" --gres=gpu:1 --time="${GPU_TIME:-08:00:00}")
    [ -n "$GPU_QOS" ] && opts+=(--qos="$GPU_QOS")
    [ -n "$GPU_ACCOUNT" ] && opts+=(-A "$GPU_ACCOUNT")   # e.g. GPU_ACCOUNT=courses for teaching-gpu
  fi
  cmd=(sbatch "${opts[@]}" --job-name="$name" health/anonymize/anon.sbatch "$cfg")
  if [ -n "$DRY" ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
done
done
if [ ${#bundle[@]} -gt 0 ]; then
  echo "one GPU job (1 GPU) for ${#bundle[@]} configs: ${bundle[*]##*/}"
  GPU_PART=$GPU_PART GPU_QOS=$GPU_QOS GPU_ACCOUNT=$GPU_ACCOUNT DRY=$DRY \
    bash health/tools/submit_gpu.sh health/anonymize/anon_multi.sbatch "${bundle[@]}"
fi
