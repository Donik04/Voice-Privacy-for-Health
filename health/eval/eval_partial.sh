#!/bin/bash
# Evaluate only the anonymized outputs that already FINISHED, one dataset at a time, while other
# anonymization jobs are still running. Edit SYS below as more configs land in health/logs/done/.
# From the repo root:
#     sbatch -p h20-gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=12:00:00 \
#            --job-name=health_eval --output=health/logs/%x-%j.out health/eval/eval_partial.sh
# Per dataset: checks, markers, wer, asv first, then diagnosis (its transcript attacker needs the
# Whisper transcripts that wer caches; run_eval.sh's fixed order runs diagnosis before wer).
# Diagnosis runs once per dataset with all of its finished systems, so the pooled-attacker
# conditions see the full pool (rerun it when BM2/BM3/B4 finish).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source env.sh

# fail fast if this torch build has no kernels for the node's GPU (H20 = sm_90, L20 = sm_89)
python - <<'EOF' || { echo "GPU check FAILED: torch cannot run on this GPU"; exit 1; }
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "archs", torch.cuda.get_arch_list())
print("gpu", torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()))
EOF

# fail fast if the VPC ASV model is missing: ASV needs both files, the diagnosis WavLM attacker the second
for f in exp/asv_ssl/embedding_model.ckpt exp/asv_ssl/WavLM-Large.pt; do
  [ -s "$f" ] || { echo "MISSING $f: download the VPC asv_ssl model on the login node first"; exit 1; }
done

B5=asrbn_hifigan_bn_tdnnf_wav2vec2_vq_48_v1
MC="mcadams mcadams_a50 mcadams_a60 mcadams_a70 mcadams_a80 mcadams_a90"
# candidate systems per dataset (output dir data/<ds>_<name>; B3 = sttts); only COMPLETE ones are used below
declare -A SYS=(
  [saarb_vowel]="$MC BM1 B4 $B5"
  [saarb_phrase]="$MC BM1 BM2 BM3 B4 $B5"
  [torgo_sentence]="$MC BM1 BM2 BM3 B4 $B5 sttts"
  [torgo_word]="$MC BM1 B4 $B5"
)
export JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-8}}

# keep a system only if its wav.scp lists every utterance of the original (finished, indexed runs);
# anything else is reported and left out, so a still-running or failed config cannot sneak in half done
for d in "${!SYS[@]}"; do
  n=$(wc -l < "data/$d/wav.scp")
  keep=()
  for s in ${SYS[$d]}; do
    m=$(wc -l < "data/${d}_$s/wav.scp" 2>/dev/null || echo 0)
    if [ "$m" -eq "$n" ]; then keep+=("$s"); else echo "SKIP ${d}_$s: $m/$n utterances in wav.scp"; fi
  done
  SYS[$d]="${keep[*]}"
  echo "$d: ${SYS[$d]}"
done

failed=()
for d in saarb_vowel saarb_phrase torgo_sentence torgo_word; do
  echo; echo "######## $d: ${SYS[$d]}  ($(date +%T))"
  SYSTEMS="${SYS[$d]}" STEPS="checks markers wer asv" bash health/eval/run_eval.sh "$d" || failed+=("$d:pass1")
  # TORGO has 15 speakers: leave-one-speaker-out instead of 5 folds of ~3 speakers (see health/README.md)
  diag=$DIAG_ARGS; [[ $d == torgo_* && $diag != *--folds* ]] && diag="$diag --folds 0"
  SYSTEMS="${SYS[$d]}" STEPS="diagnosis" DIAG_ARGS="$diag" bash health/eval/run_eval.sh "$d" || failed+=("$d:diagnosis")
done
STEPS=summary bash health/eval/run_eval.sh
echo; echo "finished $(date)   failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
