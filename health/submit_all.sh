#!/bin/bash
# Submit one Slurm job per generated config. McAdams goes to a CPU partition, everything else to GPU.
# From the repo root:
#     GPU_PART=<gpu_partition> CPU_PART=<cpu_partition> bash health/submit_all.sh            # all configs
#     GPU_PART=... CPU_PART=... bash health/submit_all.sh 'BM1__*'                            # a subset
#     DRY=1 GPU_PART=x CPU_PART=y bash health/submit_all.sh                                   # print only
# Find partition names with:  sinfo -o "%P %G %l"
# GPU_TIME sets the GPU jobs' time limit (default 08:00:00); GPU_ACCOUNT the Slurm account
# (DKUCC: GPU_PART=teaching-gpu GPU_ACCOUNT=courses).
# Skips configs that already finished (health/logs/done/<name>) or are queued/running. FORCE=1 resubmits.
# FORCE_COMPUTE=true also deletes the existing outputs and regenerates them (passed on to anon.sbatch):
#     FORCE=1 FORCE_COMPUTE=true GPU_PART=... bash health/submit_all.sh 'B4__*'
set -e
cd "$(dirname "$0")/.."
: "${GPU_PART:?set GPU_PART (see: sinfo -o \"%P %G %l\")}"
: "${CPU_PART:=$GPU_PART}"
pattern=${1:-*}
mkdir -p health/logs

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
  if [[ $name == mcadams* ]]; then
    opts=(-p "$CPU_PART" --time=08:00:00)
  else
    # a short time limit lets the scheduler backfill the job into gaps (24 h requests wait for days)
    opts=(-p "$GPU_PART" --gres=gpu:1 --time="${GPU_TIME:-08:00:00}")
    [ -n "$GPU_ACCOUNT" ] && opts+=(-A "$GPU_ACCOUNT")   # e.g. GPU_ACCOUNT=courses for teaching-gpu
  fi
  cmd=(sbatch "${opts[@]}" --job-name="$name" health/anon.sbatch "$cfg")
  if [ -n "$DRY" ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
done
