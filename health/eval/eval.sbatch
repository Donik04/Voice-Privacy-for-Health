#!/bin/bash
#SBATCH --job-name=health_eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=health/logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
# All evaluators in one GPU job (WavLM, the ASV model and Whisper use the GPU; Praat/openSMILE the CPUs).
# Once: bash health/eval/prepare_eval.sh (login node). Then, from the repo root, when the anonymization jobs are done:
#     sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/eval.sbatch                  # all datasets
#     sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/eval.sbatch torgo_sentence   # one dataset
#     STEPS="checks markers" sbatch -p <cpu_partition> health/eval/eval.sbatch                # CPU-only steps
# Environment variables (STEPS, SYSTEMS, ...) are passed through; see health/eval/run_eval.sh.
#
# Every job is recorded in results/health_eval/<YYYYmmdd-HHMM>_<job>/:
#     run.log         full output of the job
#     run_info.txt    command, settings, host/GPU, package versions, code checksums, exit status
#     summary.csv/md  the privacy-utility table (exp/health_eval/summary.*) at the end of this job
#     tables/         the per-evaluator result CSVs (exp/health_eval/<evaluator>/<dataset>/...)
# results/health_eval/latest points to the newest run. exp/health_eval/ stays the working dir and cache:
# a job with only some STEPS still summarizes older results of the other steps (see run_info.txt).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
n=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n NUMEXPR_NUM_THREADS=$n

RUN="results/health_eval/$(date +%Y%m%d-%H%M)_${SLURM_JOB_ID:-local}"
mkdir -p "$RUN"
ln -sfn "$(basename "$RUN")" results/health_eval/latest
exec > >(tee -a "$RUN/run.log") 2>&1

record() {
  local status=$?
  {
    echo "exit_status: $status"
    echo "end:         $(date '+%F %T')"
  } >> "$RUN/run_info.txt"
  [ -f exp/health_eval/summary.csv ] && cp exp/health_eval/summary.csv "$RUN/"
  [ -f exp/health_eval/summary.md ] && cp exp/health_eval/summary.md "$RUN/"
  for f in privacy_utility.csv privacy_utility.md; do
    [ -f "exp/health_eval/$f" ] && cp "exp/health_eval/$f" "$RUN/"; done
  ( cd exp/health_eval 2>/dev/null && find checks asv diagnosis markers wer vowel -mindepth 2 -maxdepth 2 \
      \( -name summary.csv -o -name problems.csv -o -name results.csv -o -name agreement.csv \
         -o -name metrics_per_seed.csv -o -name contrasts.csv -o -name sweep.csv -o -name sanity.csv \) \
      2>/dev/null | while read -r f; do
        mkdir -p "../../$RUN/tables/$(dirname "$f")"; cp "$f" "../../$RUN/tables/$f"; done ) || true
  echo "recorded in $RUN"
}
trap record EXIT

{
  echo "run:         $RUN"
  echo "job:         ${SLURM_JOB_ID:-} on $(hostname), partition ${SLURM_JOB_PARTITION:-}, ${n} CPUs"
  echo "start:       $(date '+%F %T')"
  echo "datasets:    ${*:-all with data/<ds>/labels.csv}"
  echo "STEPS:       ${STEPS:-checks markers wer diagnosis vowel asv summary}"
  echo "SYSTEMS:     ${SYSTEMS:-all found}"
  echo "extra args:  DIAG='${DIAG_ARGS:-}' ASV='${ASV_ARGS:-}' WER='${WER_ARGS:-}' MARKER='${MARKER_ARGS:-}' VOWEL='${VOWEL_ARGS:-}' ASV_CONCAT='${ASV_CONCAT:-}'"
  echo "gpu:         $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)"
  if git rev-parse --git-dir >/dev/null 2>&1; then
    echo "git commit:  $(git log -1 --format='%h %cd %s' --date=format:'%F %R' 2>/dev/null) [$(git rev-parse --abbrev-ref HEAD 2>/dev/null)]"
    dirty=$(git status --porcelain -- health/eval 2>/dev/null)
    if [ -n "$dirty" ]; then echo "git dirty:   health/eval differs from the commit:"; echo "$dirty" | sed 's/^/    /'
    else echo "git dirty:   no (health/eval matches the commit)"; fi
  fi
  echo "code md5:"
  md5sum health/eval/*.py health/eval/*.sh | sed 's/^/    /'
} > "$RUN/run_info.txt"
( set +e; [ -f env.sh ] && source env.sh >/dev/null 2>&1
  python - <<'EOF' >> "$RUN/run_info.txt" 2>&1
import importlib
print("packages:")
for m in ["torch", "speechbrain", "transformers", "sklearn", "numpy", "pandas", "opensmile", "parselmouth"]:
    try:
        print(f"    {m:13s}", getattr(importlib.import_module(m), "__version__", "?"))
    except Exception as e:
        print(f"    {m:13s} MISSING ({type(e).__name__})")
EOF
) || true

cat "$RUN/run_info.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "(no GPU)"

# Stale-code guard: the md5 list above only records what ran. Ship health/eval/CODE_MD5 with every update
# (laptop, repo root, after converting to LF: md5sum health/eval/*.py health/eval/*.sh > health/eval/CODE_MD5);
# the job stops when the evaluator files here differ from it (STALE_OK=1 to run anyway).
if [ -f health/eval/CODE_MD5 ]; then
  if ! md5sum -c --quiet health/eval/CODE_MD5 >> "$RUN/run_info.txt" 2>&1; then
    echo "evaluator code differs from health/eval/CODE_MD5 (stale or partly applied update), see $RUN/run_info.txt"
    echo "code_check:  MISMATCH" >> "$RUN/run_info.txt"
    [ -n "${STALE_OK:-}" ] || exit 1
  else
    echo "code_check:  OK (matches health/eval/CODE_MD5)" >> "$RUN/run_info.txt"
  fi
elif git rev-parse --git-dir >/dev/null 2>&1; then
  # git checkout (the normal case): the commit and dirty state in run_info.txt identify the code
  echo "code_check:  git $(git rev-parse --short HEAD 2>/dev/null) (run 'git pull' on the login node first)" >> "$RUN/run_info.txt"
else
  echo "WARNING: no health/eval/CODE_MD5, cannot tell whether this evaluator code is the current version"
  echo "code_check:  no CODE_MD5" >> "$RUN/run_info.txt"
fi

# Automatic requeue at the time limit. Slurm sends USR1 to this script 15 min before the limit
# (--signal=B:USR1@900): the script requeues the job under the same job id, so jobs that depend on it
# with --dependency=afterany keep waiting. Each restart skips the units that finished before: every step,
# and ASV per dataset (markers in exp/health_eval/.progress/<job id>/). Unfinished units start again from
# the evaluators' on-disk caches (features, transcripts, ASV embeddings). At most MAX_REQUEUE restarts (default 3).
MAX_REQUEUE=${MAX_REQUEUE:-3}
PROG="exp/health_eval/.progress/${SLURM_JOB_ID:-local}"
mkdir -p "$PROG"
echo "restart:     ${SLURM_RESTART_COUNT:-0} of max $MAX_REQUEUE" >> "$RUN/run_info.txt"
requeue() {
  echo; echo "!!! time limit in <15 min ($(date '+%F %T')), restart ${SLURM_RESTART_COUNT:-0} of $MAX_REQUEUE"
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_REQUEUE" ]; then
    echo "requeued:    $(date '+%F %T')" >> "$RUN/run_info.txt"
    scontrol requeue "$SLURM_JOB_ID" && echo "requeued job $SLURM_JOB_ID" || echo "scontrol requeue FAILED"
  else
    echo "not requeued (MAX_REQUEUE reached or not a Slurm job)"
  fi
}
trap requeue USR1

# a unit runs in the background so that the USR1 trap fires at once (bash defers traps during a foreground command)
run_unit() {  # run_unit <unit name> <STEPS> <datasets...>
  local unit=$1 steps=$2; shift 2
  if [ -f "$PROG/${unit//\//_}" ]; then echo "== $unit: done in an earlier run of this job, skipped"; return 0; fi
  STEPS="$steps" JOBS=${JOBS:-$n} bash health/eval/run_eval.sh "$@" & local pid=$! rc
  while :; do rc=0; wait $pid || rc=$?; kill -0 $pid 2>/dev/null || break; done
  [ $rc -eq 0 ] || return $rc
  date '+%F %T' > "$PROG/${unit//\//_}"
}
for s in ${STEPS:-checks markers wer diagnosis vowel asv summary}; do
  if [ "$s" = asv ] && [ $# -gt 0 ]; then
    for d in "$@"; do run_unit "asv_$d" asv "$d"; done
  else
    run_unit "$s" "$s" "$@"
  fi
done
echo "done=$(date)"
