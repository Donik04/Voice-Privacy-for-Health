#!/bin/bash
#SBATCH --job-name=anon
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=health/logs/%x-%j.out
# Partition and GPU are passed by health/anonymize/submit_all.sh (-p ... --gres=gpu:1).
# Manual use, from the repo root:
#     sbatch -p <gpu_partition> --gres=gpu:1 health/anonymize/anon.sbatch configs/health/BM1__androids_reading.yaml
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
source health/setup/cache_env.sh
# Compute nodes cannot reach Hugging Face: use only what warmup.sh cached on the login node.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
# Use only the CPUs Slurm gave the job (torch/numpy otherwise size thread pools by the whole node).
n=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n NUMEXPR_NUM_THREADS=$n

cfg=${1:?config path required}
echo "host=$(hostname)  config=$cfg  start=$(date)"
echo "code=$(git log -1 --format='%h %s' 2>/dev/null || echo 'not a git checkout')"   # which commit made these outputs
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "(no GPU)"
# FORCE_COMPUTE=true (exported by the submitting shell) deletes this system's existing outputs and
# regenerates them, e.g. to replace B4 outputs made with another voice mapping.
echo "force_compute=${FORCE_COMPUTE:-false}"
python run_anonymization.py --config "$cfg" --force_compute "${FORCE_COMPUTE:-false}"
mkdir -p health/logs/done && touch "health/logs/done/$(basename "$cfg" .yaml)"   # submit_all.sh skips finished configs
echo "done=$(date)"
