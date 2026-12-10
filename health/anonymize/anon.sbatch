#!/bin/bash
#SBATCH --job-name=anon
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=health/logs/%x-%j.out
# Run one or more anonymization configs in ONE Slurm job, one after another. The partition, the GPU and
# the time limit come from the submitting command. health/anonymize/submit_all.sh puts every GPU config
# into one such job (the course GPUs are shared, so one GPU job at a time) and the McAdams configs into
# one CPU job. Manual use, from the repo root:
#     bash health/cluster/submit_gpu.sh health/anonymize/anon.sbatch configs/health/BM1__*.yaml
#     sbatch -p <cpu_partition> health/anonymize/anon.sbatch configs/health/mcadams__torgo_sentence.yaml
# FORCE_COMPUTE=true (exported by the submitting shell) deletes this system's existing outputs and
# regenerates them, e.g. to replace B4 outputs made with another voice mapping.
# Each config logs to health/logs/<config>-<jobid>.out and gets health/logs/done/<config> when it finishes.
# Finished configs are skipped. This job's own log lists start, end and exit code of every config.
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
source health/setup/cache_env.sh
# Compute nodes cannot reach Hugging Face: use only what warmup.sh cached on the login node.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
# Use only the CPUs Slurm gave the job (torch/numpy otherwise size thread pools by the whole node).
n=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n NUMEXPR_NUM_THREADS=$n
mkdir -p health/logs/done
[ $# -gt 0 ] || { echo "usage: sbatch health/anonymize/anon.sbatch <config.yaml>..."; exit 1; }

echo "host=$(hostname)  start=$(date)  force_compute=${FORCE_COMPUTE:-false}"
echo "code=$(git log -1 --format='%h %s' 2>/dev/null || echo 'not a git checkout')"   # which commit made these outputs
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "(no GPU)"

todo=()
for cfg in "$@"; do
  [ -f "$cfg" ] || { echo "missing config: $cfg"; exit 1; }
  name=$(basename "$cfg" .yaml)
  if [ -e "health/logs/done/$name" ]; then echo "skip $name (finished)"; else todo+=("$cfg"); fi
done
echo "todo: $(for c in "${todo[@]}"; do basename "$c" .yaml; done | tr '\n' ' ')"   # read by health/cluster/status.sh

fails=0
for cfg in "${todo[@]}"; do
  name=$(basename "$cfg" .yaml)
  # another job (e.g. a CPU run of the same config) may have finished it meanwhile
  if [ -e "health/logs/done/$name" ]; then echo "$(date +%T)  skip  $name (finished elsewhere)"; continue; fi
  echo "$(date +%T)  start $name"
  rc=0
  python run_anonymization.py --config "$cfg" --force_compute "${FORCE_COMPUTE:-false}" \
    > "health/logs/$name-$SLURM_JOB_ID.out" 2>&1 || rc=$?
  [ $rc = 0 ] && touch "health/logs/done/$name" || fails=$((fails + 1))
  echo "$(date +%T)  end   $name  exit=$rc"
done
echo "done=$(date)  failed configs: $fails  (logs: health/logs/<config>-$SLURM_JOB_ID.out)"
[ $fails = 0 ]
