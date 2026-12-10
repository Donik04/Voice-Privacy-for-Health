#!/bin/bash
# One script for the whole anonymization stage: install -> data -> configs -> Slurm jobs.
# Run on the DKUCC LOGIN node from the repo root. Safe to rerun: finished steps are skipped.
#
#   ANDROIDS_DIR=$PWD/datasets/corpora/Androids-Corpus bash health/anonymize/run_all.sh
#
# Settings (environment variables):
#   DATA_DIR      optional, default <repo>/datasets. Folder for the datasets (~30 GB free):
#                 corpora/ = original downloads, wav16k/ = 16 kHz copies. Not the repo's data/
#                 folder, which holds the VPC data lists (wav.scp etc.).
#   SKIP_SAARBRUECKEN=1  don't download/prepare Saarbruecken (default: download ~12 GB from Zenodo).
#   SAARB_CATS    optional. Saarbruecken categories to download (default: see download_saarbruecken.sh).
#   ANDROIDS_DIR  optional. Unzipped Androids corpus (needs Reading-Task/ and Interview-Task/).
#                 Leave unset to skip Androids (it cannot be downloaded from the command line).
#   IPVS_DIR      optional, default <DATA_DIR>/corpora/Italian-PVS. Italian Parkinson's Voice and Speech
#                 (IEEE DataPort, needs a login: upload it by hand). Skipped when the folder is missing.
#   IPVS_YOUNG=1  also include its 15 young healthy controls (default: PD vs elderly controls only).
#   NEUROVOZ_DIR  optional, default <DATA_DIR>/corpora/NeuroVoz. Restricted Zenodo record (DUA): upload the
#                 unzipped release by hand. Skipped when missing. NEUROVOZ_ARGS="--sex_one_is female" if the
#                 manifest builder's pitch check says the Sex column is coded the other way round.
#   kNN-VC and the resynthesis control are configured only after health/anonymize/knnvc/apply_knnvc_bundle.sh.
#   GPU_PART / CPU_PART  optional. Slurm partitions; default course_stats402 (with qos_course_stats402) for both.
#   WARMUP=1      pre-fetch lazily-downloaded models on the login node (if compute nodes lack internet).
#   DRY=1         do everything except submitting; prints the sbatch commands instead.
#   SKIP_INSTALL=1  skip the installer (e.g. when it already succeeded).
set -e
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-$PWD/datasets}
mkdir -p "$DATA_DIR/corpora"
TORGO_DIR=${TORGO_DIR:-$DATA_DIR/corpora/TORGO}
WAV16=$DATA_DIR/wav16k
source env.sh
source health/setup/cache_env.sh
mkdir -p health/data/manifests health/logs

step() { echo; echo "================ $* ================"; }

# ---------------------------------------------------------------- 1. models
if [ -z "$SKIP_INSTALL" ]; then
  step "1/6 install all anonymization pipelines + models"
  bash health/setup/install_all_anonymizers.sh
fi

# ---------------------------------------------------------------- 2. data
step "2/6 download TORGO -> $TORGO_DIR"
bash health/data/download/download_torgo.sh "$TORGO_DIR"
SAARB_DIR=$DATA_DIR/corpora/Saarbruecken
if [ -z "$SKIP_SAARBRUECKEN" ]; then
  step "2b/6 download Saarbruecken -> $SAARB_DIR"
  bash health/data/download/download_saarbruecken.sh "$SAARB_DIR" $SAARB_CATS
fi

# ---------------------------------------------------------------- 3. manifests + 16 kHz data dirs
prep() {  # prep <manifest> <name> <task>
  if [ -f "data/$2/wav.scp" ]; then echo "data/$2 exists, skipping (delete it to rebuild)"; return; fi
  python health/data/prepare_corpus.py --manifest "$1" --name "$2" --task "$3" --wav_out "$WAV16/$2"
}

step "3/6 manifests and data dirs"
FULL=()   # datasets with running speech: every system
WORDS=()  # single words / short items: no transcript-based systems
python health/data/manifests/make_manifest_torgo.py "$TORGO_DIR" health/data/manifests/torgo.csv
prep health/data/manifests/torgo.csv torgo_sentence sentence; FULL+=(torgo_sentence)
prep health/data/manifests/torgo.csv torgo_word word; WORDS+=(torgo_word)

if [ -z "$SKIP_SAARBRUECKEN" ]; then
  python health/data/manifests/make_manifest_saarbruecken.py "$SAARB_DIR" health/data/manifests/saarbruecken.csv
  prep health/data/manifests/saarbruecken.csv saarb_phrase phrase; FULL+=(saarb_phrase)
  prep health/data/manifests/saarbruecken.csv saarb_vowel vowel; WORDS+=(saarb_vowel)
fi

IPVS_DIR=${IPVS_DIR:-$DATA_DIR/corpora/Italian-PVS}
if [ -d "$IPVS_DIR" ]; then
  python health/data/manifests/make_manifest_ipvs.py "$IPVS_DIR" health/data/manifests/ipvs.csv ${IPVS_YOUNG:+--with_young}
  prep health/data/manifests/ipvs.csv ipvs_reading reading; FULL+=(ipvs_reading)
  prep health/data/manifests/ipvs.csv ipvs_phrases phrases; FULL+=(ipvs_phrases)
  prep health/data/manifests/ipvs.csv ipvs_words words; FULL+=(ipvs_words)
  prep health/data/manifests/ipvs.csv ipvs_ddk ddk; WORDS+=(ipvs_ddk)
  prep health/data/manifests/ipvs.csv ipvs_vowel vowel; WORDS+=(ipvs_vowel)
else
  echo "no Italian PVS corpus at $IPVS_DIR: skipping it (set IPVS_DIR)"
fi

NEUROVOZ_DIR=${NEUROVOZ_DIR:-$DATA_DIR/corpora/NeuroVoz}
if [ -d "$NEUROVOZ_DIR" ]; then
  python health/data/manifests/make_manifest_neurovoz.py "$NEUROVOZ_DIR" health/data/manifests/neurovoz.csv $NEUROVOZ_ARGS
  prep health/data/manifests/neurovoz.csv neurovoz_sentences sentences; FULL+=(neurovoz_sentences)
  prep health/data/manifests/neurovoz.csv neurovoz_monologue monologue; FULL+=(neurovoz_monologue)
  prep health/data/manifests/neurovoz.csv neurovoz_ddk ddk; WORDS+=(neurovoz_ddk)
  prep health/data/manifests/neurovoz.csv neurovoz_vowel vowel; WORDS+=(neurovoz_vowel)
else
  echo "no NeuroVoz corpus at $NEUROVOZ_DIR: skipping it (set NEUROVOZ_DIR)"
fi

if [ -n "$ANDROIDS_DIR" ]; then
  python health/data/manifests/make_manifest_androids.py "$ANDROIDS_DIR" health/data/manifests/androids.csv
  prep health/data/manifests/androids.csv androids_reading reading; FULL+=(androids_reading)
  prep health/data/manifests/androids.csv androids_interview interview; FULL+=(androids_interview)
else
  echo "ANDROIDS_DIR not set: skipping Androids"
fi

# ---------------------------------------------------------------- 4. warm-up (optional)
if [ -n "$WARMUP" ]; then
  step "4/6 warm-up: cache lazily-downloaded models"
  bash health/setup/warmup.sh "${FULL[0]}"
else
  step "4/6 warm-up skipped (set WARMUP=1 if compute nodes have no internet)"
fi

# ---------------------------------------------------------------- 5. configs
step "5/6 configs"
VPC_SYS=(mcadams BM1 BM2 BM3 B3 B4 B5)
SIG_SYS=(mcadams BM1 B4 B5)          # no Whisper/phone-ASR systems for vowels, DDK, single words
if [ -f third_party/knn-vc/matcher.py ] && [ -f exp/knnvc_targets/pool.csv ]; then
  VPC_SYS+=(knnvc resynth); SIG_SYS+=(knnvc resynth)
else
  echo "kNN-VC not installed (health/anonymize/knnvc/apply_knnvc_bundle.sh): no knnvc / resynth configs"
fi
[ ${#FULL[@]} -gt 0 ] && python health/anonymize/make_configs.py "${FULL[@]}" --systems "${VPC_SYS[@]}"   # B3 only for English
[ ${#WORDS[@]} -gt 0 ] && python health/anonymize/make_configs.py "${WORDS[@]}" --systems "${SIG_SYS[@]}"

# ---------------------------------------------------------------- 6. submit
step "6/6 submit"
GPU_PART=${GPU_PART:-course_stats402}; CPU_PART=${CPU_PART:-$GPU_PART}
echo "GPU partition: $GPU_PART   CPU partition: $CPU_PART"
# one call, so that on the course partition all configs go into a single 1-GPU job
pats=(); for d in "${FULL[@]}" "${WORDS[@]}"; do pats+=("*__$d"); done
[ ${#pats[@]} -gt 0 ] && GPU_PART=$GPU_PART CPU_PART=$CPU_PART DRY=$DRY bash health/anonymize/submit_all.sh "${pats[@]}"
echo
[ -n "$DRY" ] && echo "DRY run: nothing submitted." || echo "Submitted. Watch with:  squeue -u \$USER   logs: health/logs/"
echo "Output: data/<dataset>_<system>/  e.g. data/torgo_sentence_BM1/"
