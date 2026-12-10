#!/bin/bash
#SBATCH --job-name=diagnose
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=health/logs/%x-%j.out
# Diagnose every raw corpus in datasets/corpora (CPU only). From the repo root:
#     sbatch -p <cpu_partition> health/data/diagnose.sbatch
# Result: health/diagnostics/report.txt  (+ one <corpus>_files.csv per corpus)
# Corpora that are not there are skipped. Extra arguments go to diagnose_corpora.py (e.g. --headers_only).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
C=${DATA_DIR:-$PWD/datasets}/corpora
args=()
[ -d "$C/TORGO" ]           && args+=(--torgo "$C/TORGO")
[ -d "$C/Saarbruecken" ]    && args+=(--saarb "$C/Saarbruecken")
[ -d "$C/Androids-Corpus" ] && args+=(--androids "$C/Androids-Corpus")
[ -d "$C/Italian-PVS" ]     && args+=(--italian "$C/Italian-PVS")
echo "host=$(hostname)  start=$(date)  corpora: ${args[*]}"
python health/data/diagnose_corpora.py "${args[@]}" --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
echo "done=$(date)"
