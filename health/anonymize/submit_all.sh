#!/bin/bash
# Submit the generated configs as at most two Slurm jobs of health/anonymize/anon.sbatch: one GPU job with
# every neural system (through health/cluster/submit_gpu.sh, which refuses while you already have a GPU
# job) and one CPU job with the McAdams configs. From the repo root:
#     bash health/anonymize/submit_all.sh                     # all configs
#     bash health/anonymize/submit_all.sh 'BM1__*'            # a subset (several patterns allowed: 'B4__*' 'BM2__*')
#     DRY=1 bash health/anonymize/submit_all.sh               # print only
# GPU_PART defaults to the STATS 402 course partition, course_stats402, submitted with
# --qos=qos_course_stats402 as DKUCC requires (GPU_QOS overrides, GPU_ACCOUNT sets -A, default none).
# CPU_PART defaults to GPU_PART. When the two are the same, McAdams runs inside the GPU job.
# GPU_TIME sets the GPU job's time limit (default: the 2-day limit of anon.sbatch).
# Skips configs that already finished (health/logs/done/<name>). FORCE=1 resubmits them.
# FORCE_COMPUTE=true also deletes the existing outputs and regenerates them (passed on to anon.sbatch):
#     FORCE=1 FORCE_COMPUTE=true bash health/anonymize/submit_all.sh 'B4__*'
set -e
cd "$(dirname "$0")/../.."
: "${GPU_PART:=course_stats402}"
if [ "$GPU_PART" = course_stats402 ]; then GPU_QOS=${GPU_QOS-qos_course_stats402}; fi
: "${CPU_PART:=$GPU_PART}"
[ $# -gt 0 ] || set -- '*'
mkdir -p health/logs
gpu=(); cpu=()

for pattern in "$@"; do
  for cfg in configs/health/${pattern}.yaml; do
    [ -e "$cfg" ] || { echo "no configs match configs/health/${pattern}.yaml"; exit 1; }
    name=$(basename "$cfg" .yaml)
    if [ -z "$FORCE" ] && [ -e "health/logs/done/$name" ]; then echo "skip $name (finished)"; continue; fi
    if [[ $name == mcadams* ]] && [ "$CPU_PART" != "$GPU_PART" ]; then cpu+=("$cfg"); else gpu+=("$cfg"); fi
  done
done

if [ ${#cpu[@]} -gt 0 ]; then
  echo "one CPU job for ${#cpu[@]} McAdams configs"
  cmd=(sbatch -p "$CPU_PART" --time=08:00:00 health/anonymize/anon.sbatch "${cpu[@]}")
  if [ -n "$DRY" ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
fi
if [ ${#gpu[@]} -gt 0 ]; then
  echo "one GPU job (1 GPU) for ${#gpu[@]} configs: ${gpu[*]##*/}"
  GPU_PART=$GPU_PART GPU_QOS=$GPU_QOS GPU_ACCOUNT=$GPU_ACCOUNT GPU_TIME=$GPU_TIME DRY=$DRY \
    bash health/cluster/submit_gpu.sh health/anonymize/anon.sbatch "${gpu[@]}"
fi
