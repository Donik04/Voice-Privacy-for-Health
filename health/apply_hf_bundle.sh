#!/bin/bash
# Run on the CLUSTER from the repo root after uploading uploads/offline_hf (tools/build_hf_bundle.sh).
# Places each Hugging Face file where its library looks for it, so nothing is downloaded at run time.
# Existing copies (e.g. half-finished downloads from earlier attempts) are overwritten with the bundle's.
#     bash health/apply_hf_bundle.sh offline_hf
set -e
cd "$(dirname "$0")/.."
B=$(cd "${1:-offline_hf}" && pwd)
repo=$PWD
check_bundle() {  # stop unless every file listed in SHA256SUMS arrived intact
  local name; name=$(basename "$B")
  echo "== checking checksums of $B"
  if [ ! -f "$B/SHA256SUMS" ]; then
    echo "STOP: $B/SHA256SUMS is missing, so the upload of $name is incomplete. Upload it again:"
    echo "   scp -r uploads/$name dkucc:STATS-402/Voice-Privacy-Challenge-2026/"; exit 1
  fi
  local bad; bad=$(cd "$B" && sha256sum -c SHA256SUMS 2>/dev/null | grep -v ': OK$' | sed 's/: .*//')
  if [ -n "$bad" ]; then
    echo "STOP: these files are missing or incomplete (the upload was cut off). Nothing was changed."
    echo "Re-send each one from PowerShell, then run this script again:"
    for f in $bad; do
      d=$(dirname "$f"); [ "$d" = . ] && d= || d="$d/"
      echo "   scp uploads/$name/$f dkucc:STATS-402/Voice-Privacy-Challenge-2026/$name/$d"
    done
    exit 1
  fi
  echo "   all $(wc -l < "$B/SHA256SUMS") files intact"
}
check_bundle

hf_cache() {  # hf_cache <cache_dir> <org/name> <commit> <src dir>: build the standard HF cache layout
  local d="$1/models--${2/\//--}"
  mkdir -p "$d/refs" "$d/snapshots/$3"
  printf '%s' "$3" > "$d/refs/main"
  cp -f "$4"/* "$d/snapshots/$3/"
  echo "   $2 -> $d"
}

echo "== BM2/BM3"
hf_cache exp/sttts_multi_models/whisper-large-v3 openai/whisper-large-v3 \
  06f233fe06e710322aca913c1bc4249a0d71fce1 "$B/whisper"
mkdir -p exp/sttts_multi_models/spkrec-ecapa-voxceleb            # SpeechBrain savedir (flat)
cp -f "$B"/ecapa/* exp/sttts_multi_models/spkrec-ecapa-voxceleb/
cp -f "$B/ecapa/label_encoder.txt" exp/sttts_multi_models/spkrec-ecapa-voxceleb/label_encoder.ckpt
echo "   speechbrain/spkrec-ecapa-voxceleb -> exp/sttts_multi_models/spkrec-ecapa-voxceleb"
iso=anonymization/modules/sttts_multi/tts/IMSToucan/Preprocessing/multilinguality/iso_lookup.json
cp -f "$B/iso_lookup.json" "$iso" && echo "   $iso"

echo "== B4 (NAC)"
mkdir -p exp/nac_models
for f in text_2.pt coarse_2.pt fine_2.pt; do cp -f "$B/bark/$f" exp/nac_models/; done
echo "   Bark checkpoints -> exp/nac_models"
hf_cache "$repo/.cache/huggingface/hub" facebook/hubert-base-ls960 \
  dba3bb02fda4248b6e082697eee756de8fe8aa8a "$B/hubert"            # HF_HOME/hub (cache_env.sh)
tok=$HOME/.local/share/tts/suno/bark_v0                             # coqui-TTS Bark cache dir
mkdir -p "$tok" && cp -f "$B/bark_tokenizer.pth" "$tok/tokenizer.pth" && echo "   tokenizer -> $tok/tokenizer.pth"
ck=$repo/.cache/torch/hub/checkpoints                               # TORCH_HOME/hub (cache_env.sh)
mkdir -p "$ck" && cp -f "$B/encodec_24khz-d7cc33bc.th" "$ck/" && echo "   EnCodec -> $ck"

echo "== shortcuts in models/"
bash health/make_models_view.sh
echo "Done. Hugging Face files are in place; jobs run with HF_HUB_OFFLINE=1 (anon.sbatch)."
