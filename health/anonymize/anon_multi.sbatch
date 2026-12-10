#!/bin/bash
#SBATCH --job-name=anon_multi
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=health/logs/%x-%j.out
# Several anonymization configs in ONE Slurm job on ONE GPU: the configs run one after another.
# We submit 1 GPU job at a time (DKUCC course partition course_stats402, shared by the class), so this is the way to run
# many configs there. The job refuses to start with more than 1 GPU unless MULTI_GPU_OK=1 is exported
# (only for partitions that allow it, e.g. common-gpu L20/H20).
# Prefer health/tools/submit_gpu.sh, which also refuses to submit while you already have a GPU job:
#     FORCE_COMPUTE=true bash health/tools/submit_gpu.sh health/anonymize/anon_multi.sbatch configs/health/B4__*.yaml
# FORCE_COMPUTE=true (exported by the submitting shell) deletes and regenerates existing outputs.
# Each config logs to health/logs/<config>-<jobid>.out and gets health/logs/done/<config> when it
# finishes, like anon.sbatch; configs that are already done are skipped. This file's own log
# (health/logs/anon_multi-<jobid>.out) lists start / end / exit code of every config.
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
source health/setup/cache_env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
mkdir -p health/logs/done

IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
n=${#gpus[@]}
if [ "$n" -gt 1 ] && [ -z "$MULTI_GPU_OK" ]; then
  echo "refusing to run on $n GPUs: request --gres=gpu:1 (or export MULTI_GPU_OK=1 where the partition allows it)"; exit 1
fi
per=$(( ${SLURM_CPUS_PER_TASK:-8} / n )); [ $per -ge 1 ] || per=1
export OMP_NUM_THREADS=$per MKL_NUM_THREADS=$per OPENBLAS_NUM_THREADS=$per NUMEXPR_NUM_THREADS=$per
echo "host=$(hostname)  gpus=${gpus[*]}  cpus/config=$per  start=$(date)"
echo "code=$(git log -1 --format='%h %s' 2>/dev/null || echo 'not a git checkout')  force_compute=${FORCE_COMPUTE:-false}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

todo=()
for cfg in "$@"; do
  [ -f "$cfg" ] || { echo "missing config: $cfg"; exit 1; }
  name=$(basename "$cfg" .yaml)
  if [ -e "health/logs/done/$name" ]; then echo "skip $name (finished)"; else todo+=("$cfg"); fi
done
echo "${#todo[@]} configs to run on $n GPUs"
echo "todo: $(for c in "${todo[@]}"; do basename "$c" .yaml; done | tr '\n' ' ')"   # read by health/tools/status.sh

declare -a pid slotname
fails=0
reap() {  # reap <slot>: wait for the config in that slot and report it
  local s=$1 rc=0
  wait "${pid[$s]}" || rc=$?
  echo "$(date +%T)  end   ${slotname[$s]}  (GPU ${gpus[$s]})  exit=$rc"
  [ $rc = 0 ] || fails=$((fails + 1))
  pid[$s]=
}
for cfg in "${todo[@]}"; do
  name=$(basename "$cfg" .yaml)
  while :; do  # find a free GPU slot
    for s in "${!gpus[@]}"; do
      if [ -z "${pid[$s]}" ]; then break 2; fi
      if ! kill -0 "${pid[$s]}" 2>/dev/null; then reap "$s"; break 2; fi
    done
    sleep 20
  done
  # re-check: another job (e.g. a CPU run of the same config) may have finished it meanwhile
  if [ -e "health/logs/done/$name" ]; then echo "$(date +%T)  skip  $name (finished elsewhere)"; continue; fi
  [ -f "$cfg" ] || { echo "$(date +%T)  FAIL  $name (config $cfg disappeared; was configs/health/ regenerated?)"; fails=$((fails + 1)); continue; }
  echo "$(date +%T)  start $name  (GPU ${gpus[$s]})"
  ( CUDA_VISIBLE_DEVICES=${gpus[$s]} python run_anonymization.py --config "$cfg" \
      --force_compute "${FORCE_COMPUTE:-false}" && touch "health/logs/done/$name" ) > "health/logs/$name-$SLURM_JOB_ID.out" 2>&1 &
  pid[$s]=$!; slotname[$s]=$name
  sleep 30   # stagger start-ups (each run first calls its pipeline's install.sh)
done
for s in "${!gpus[@]}"; do [ -n "${pid[$s]}" ] && reap "$s"; done
echo "done=$(date)  failed configs: $fails  (logs: health/logs/<config>-$SLURM_JOB_ID.out)"
[ $fails = 0 ]
