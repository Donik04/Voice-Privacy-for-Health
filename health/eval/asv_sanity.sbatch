#!/bin/bash
#SBATCH --job-name=asv_sanity
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=health/logs/%x-%j.out
# ASV evaluator sanity checks (health/eval/asv_sanity.py), from the repo root:
#     sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/asv_sanity.sbatch
#     sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/asv_sanity.sbatch saarb_vowel torgo_sentence
# Do not run it while an eval job is running: both write the embedding cache exp/health_eval/asv/_emb/.
# One GPU job at a time: chain it with  --dependency=afterany:<eval job id>
# Result: exp/health_eval/asv/_sanity/report.txt
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f env.sh ] && source env.sh
[ -f health/setup/cache_env.sh ] && source health/setup/cache_env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1} PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "(no GPU)"
python health/eval/asv_sanity.py "$@" $SANITY_ARGS
