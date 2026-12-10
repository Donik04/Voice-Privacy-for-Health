#!/bin/bash
# Run the evaluators on every anonymized output, in order:
#   checks (5) -> markers (3) -> wer (4) -> diagnosis (2) -> vowel (6) -> asv (1) -> summary
# (vowel after markers and diagnosis: it reuses their formant and WavLM caches; it skips datasets without
#  sustained vowels)
# (wer before diagnosis: the transcript attacker in eval_diagnosis.py reads the Whisper transcripts)
# From the repo root (inside a GPU job: see health/eval/eval.sbatch):
#     bash health/eval/run_eval.sh                                  # every data/<ds>/labels.csv
#     bash health/eval/run_eval.sh torgo_sentence saarb_phrase      # some datasets
#     STEPS="checks markers" bash health/eval/run_eval.sh           # some evaluators
#     SYSTEMS="BM1 mcadams" bash health/eval/run_eval.sh            # some systems
# Settings:
#   STEPS          default "checks markers wer diagnosis vowel asv summary"
#   SYSTEMS        default: every data/<ds>_*/ found
#   JOBS           CPU workers for Praat / openSMILE (default: nproc)
#   CHECK_FAIL_OK=1  continue even when the output checks FAIL
#   DIAG_ARGS / ASV_ARGS / WER_ARGS / MARKER_ARGS / VOWEL_ARGS   extra arguments for one evaluator
#   ASV_CONCAT=1   also run the ASV with concatenated enrollment (eval_asv.py --enroll_mode concat), for
#                  corpora of short items where asv_sanity.py says the mean enrollment is too weak
#   UTT_LIST       restrict every evaluator to the utterance ids in these files (space-separated), e.g. the
#                  age-matched list milestone1/EDA-code/outputs/clean/saarb_phrase_matched_utts.txt;
#                  results go to <evaluator>/<dataset>@$UTT_TAG/ (UTT_TAG default: subset), full-set results stay.
#                  The analysis subsets written by health/data/annotate_labels.py (run it once first):
#                    UTT_LIST="data/saarb_phrase/subsets/matched.txt data/torgo_sentence/subsets/shared.txt" \
#                    UTT_TAG=main bash health/eval/run_eval.sh saarb_phrase torgo_sentence
#                  (a dataset none of whose ids is in the lists is skipped)
# Speaker-level scores (diagnosis AUC, marker effects, per-speaker WER) are computed per labels.csv `unit`
# when annotate_labels.py has added it: a speaker recorded under both labels counts as two units.
# Cross-task ASV enrollment is used automatically where speakers have one recording per task:
#   androids_reading enrolled from androids_interview, saarb_phrase from saarb_vowel,
#   ipvs_phrases and ipvs_words from ipvs_reading, neurovoz_monologue from neurovoz_sentences.
set -e
cd "$(dirname "$0")/../.."
[ -f env.sh ] && source env.sh
[ -f health/setup/cache_env.sh ] && source health/setup/cache_env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONUNBUFFERED=1

STEPS=${STEPS:-"checks markers wer diagnosis vowel asv summary"}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 8)}
datasets=("$@")
if [ ${#datasets[@]} -eq 0 ]; then
  for f in data/*/labels.csv; do
    [ -e "$f" ] || continue
    d=$(basename "$(dirname "$f")")
    [[ $d == warmup* ]] && continue
    # anonymized outputs carry a copy of labels.csv too: skip data/<ds>_<system>/ when data/<ds>/ exists
    anon=
    for o in data/*/labels.csv; do
      p=$(basename "$(dirname "$o")")
      [[ $d == "${p}_"* ]] && { anon=1; break; }
    done
    [ -n "$anon" ] && continue
    datasets+=("$d")
  done
fi
[ ${#datasets[@]} -gt 0 ] || { echo "no data/<dataset>/labels.csv found (run prepare_corpus.py first)"; exit 1; }
sys_args=(); [ -n "$SYSTEMS" ] && sys_args=(--systems $SYSTEMS)
sub_args=(); [ -n "$UTT_LIST" ] && sub_args=(--utt_list $UTT_LIST --tag "${UTT_TAG:-subset}")
has() { [[ " $STEPS " == *" $1 "* ]]; }
step() { echo; echo "================ $* ================"; }
echo "datasets: ${datasets[*]}"
echo "steps:    $STEPS"
[ -n "$UTT_LIST" ] && echo "subset:   $UTT_LIST (tag ${UTT_TAG:-subset})"

if has checks; then
  step "5 output checks"
  if ! python health/eval/check_outputs.py "${datasets[@]}" "${sys_args[@]}" --jobs "$JOBS"; then
    [ -n "$CHECK_FAIL_OK" ] || { echo "checks FAILED: see exp/health_eval/checks/*/summary.csv (CHECK_FAIL_OK=1 to continue)"; exit 1; }
  fi
fi
if has markers; then
  step "3 clinical acoustic markers"
  python health/eval/eval_markers.py "${datasets[@]}" "${sys_args[@]}" "${sub_args[@]}" --jobs "$JOBS" $MARKER_ARGS
fi
if has wer; then
  step "4 intelligibility (WER)"
  python health/eval/eval_wer.py "${datasets[@]}" "${sys_args[@]}" "${sub_args[@]}" $WER_ARGS
fi
if has diagnosis; then
  step "2 diagnosis classifier"
  python health/eval/eval_diagnosis.py "${datasets[@]}" "${sys_args[@]}" "${sub_args[@]}" $DIAG_ARGS
fi
if has vowel; then
  step "6 sustained-vowel identity"
  python health/eval/eval_vowel.py "${datasets[@]}" "${sys_args[@]}" "${sub_args[@]}" --jobs "$JOBS" $VOWEL_ARGS
fi
if has asv; then
  step "1 speaker verification (EER)"
  specs=()
  for d in "${datasets[@]}"; do
    case $d in
      androids_reading) e=androids_interview ;;
      saarb_phrase)     e=saarb_vowel ;;
      ipvs_phrases|ipvs_words) e=ipvs_reading ;;
      neurovoz_monologue) e=neurovoz_sentences ;;
      *)                e= ;;
    esac
    if [ -n "$e" ] && [ -f "data/$e/wav.scp" ]; then specs+=("$d:$e"); else specs+=("$d"); fi
  done
  python health/eval/eval_asv.py "${specs[@]}" "${sys_args[@]}" "${sub_args[@]}" $ASV_ARGS
  if [ -n "$ASV_CONCAT" ]; then
    python health/eval/eval_asv.py "${specs[@]}" "${sys_args[@]}" "${sub_args[@]}" --enroll_mode concat $ASV_ARGS
  fi
fi
if has summary; then
  step "summary"
  python health/eval/summarize.py
  # a failed run must not leave an older table behind for eval.sbatch to archive under this job
  rm -f exp/health_eval/privacy_utility.csv exp/health_eval/privacy_utility.md
  python health/eval/privacy_utility.py || echo "privacy_utility.md not written (see error above)"
  python health/eval/report.py || echo "report.html not written (see error above)"
fi
echo; echo "results: exp/health_eval/   (summary.csv/md; privacy_utility.csv/md = privacy vs health AUROC with CIs)"
