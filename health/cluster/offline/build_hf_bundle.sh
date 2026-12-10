#!/bin/bash
# Run on the LAPTOP (Git Bash). Downloads every Hugging Face file the anonymizers load at run time
# (~16 GB), pinned to fixed commits, into uploads/offline_hf/. Resumable: rerun to continue.
#     bash health/cluster/offline/build_hf_bundle.sh
# On the cluster, health/cluster/offline/apply_hf_bundle.sh puts each file where its library looks for it.
set -e
here="$(cd "$(dirname "$0")/../../.." && pwd)"
out="${1:-$here/uploads/offline_hf}"
mkdir -p "$out"; cd "$out"
HF=https://huggingface.co

# local name | url | md5 that the code checks (optional)
W=$HF/openai/whisper-large-v3/resolve/06f233fe06e710322aca913c1bc4249a0d71fce1
E=$HF/speechbrain/spkrec-ecapa-voxceleb/resolve/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
H=$HF/facebook/hubert-base-ls960/resolve/dba3bb02fda4248b6e082697eee756de8fe8aa8a
B=$HF/erogol/bark/resolve/e60f0e46e8375bda0991dd81f7d92825414f25dc
assets=(
  # BM2/BM3: Whisper-large-v3 (ASR) -- fp16 safetensors + tokenizer/processor files
  "whisper/model.safetensors|$W/model.safetensors|"
  "whisper/config.json|$W/config.json|"
  "whisper/generation_config.json|$W/generation_config.json|"
  "whisper/preprocessor_config.json|$W/preprocessor_config.json|"
  "whisper/tokenizer.json|$W/tokenizer.json|"
  "whisper/tokenizer_config.json|$W/tokenizer_config.json|"
  "whisper/vocab.json|$W/vocab.json|"
  "whisper/merges.txt|$W/merges.txt|"
  "whisper/added_tokens.json|$W/added_tokens.json|"
  "whisper/special_tokens_map.json|$W/special_tokens_map.json|"
  "whisper/normalizer.json|$W/normalizer.json|"
  # BM2/BM3: SpeechBrain ECAPA speaker encoder
  "ecapa/hyperparams.yaml|$E/hyperparams.yaml|"
  "ecapa/embedding_model.ckpt|$E/embedding_model.ckpt|"
  "ecapa/mean_var_norm_emb.ckpt|$E/mean_var_norm_emb.ckpt|"
  "ecapa/classifier.ckpt|$E/classifier.ckpt|"
  "ecapa/label_encoder.txt|$E/label_encoder.txt|"
  "ecapa/config.json|$E/config.json|"
  # BM2/BM3: Toucan language table (installer)
  "iso_lookup.json|$HF/Flux9665/ToucanTTS/resolve/e0afe0ef703d2178dd7dc74ec298693ddb10e720/iso_lookup.json|"
  # B4 (NAC): Bark checkpoints (md5 is checked by the NAC code; a mismatch deletes the file)
  "bark/text_2.pt|$B/text_2.pt|54afa89d65e318d4f5f80e8e8799026a"
  "bark/coarse_2.pt|$B/coarse_2.pt|8a98094e5e3a255a5c9c0ab7efe8fd28"
  "bark/fine_2.pt|$B/fine_2.pt|59d184ed44e3650774a2f0503a48a97b"
  # B4 (NAC): HuBERT features, HuBERT->semantic tokenizer, EnCodec decoder
  "hubert/config.json|$H/config.json|"
  "hubert/preprocessor_config.json|$H/preprocessor_config.json|"
  "hubert/pytorch_model.bin|$H/pytorch_model.bin|"
  "bark_tokenizer.pth|$HF/GitMylo/bark-voice-cloning/resolve/c26e70f3311c6973ca86511dd18b6a8ee073e830/quantifier_hubert_base_ls960_14.pth|"
  "encodec_24khz-d7cc33bc.th|https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th|"
)

fail=0
for a in "${assets[@]}"; do
  IFS='|' read -r name url md5 <<< "$a"
  mkdir -p "$(dirname "$name")"
  size=$(curl -sIL --max-time 60 "$url" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  have=$( [ -f "$name" ] && stat -c %s "$name" || echo 0 )
  if [ -n "$size" ] && [ "$have" = "$size" ]; then echo "ok    $name"; continue; fi
  echo "get   $name ($(( ${size:-0} / 1048576 )) MB)"
  # Large files: the connection often drops mid-transfer (curl error 56), so keep resuming.
  for try in $(seq 1 40); do
    curl -fL --retry 5 --retry-delay 5 --retry-all-errors -C - -o "$name" "$url" && break
    have=$( [ -f "$name" ] && stat -c %s "$name" || echo 0 )
    [ -n "$size" ] && [ "$have" = "$size" ] && break
    echo "   dropped at $(( have / 1048576 )) MB, resuming (attempt $try/40)"; sleep 5
  done
  have=$( [ -f "$name" ] && stat -c %s "$name" || echo 0 )
  if [ -n "$size" ] && [ "$have" != "$size" ]; then echo "FAIL  $name: $have bytes, expected $size"; fail=1; continue; fi
  echo "ok    $name"
done

for a in "${assets[@]}"; do  # Bark checksums must match exactly, or NAC deletes and re-downloads them
  IFS='|' read -r name url md5 <<< "$a"
  [ -n "$md5" ] && [ -f "$name" ] || continue
  size=$(curl -sIL --max-time 60 "$url" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  [ "$(stat -c %s "$name")" = "$size" ] || continue   # incomplete: keep it so the next run resumes
  if [ "$(md5sum "$name" | cut -d' ' -f1)" = "$md5" ]; then echo "md5 ok $name"
  else echo "md5 BAD $name (deleting; rerun)"; rm -f "$name"; fail=1; fi
done

[ $fail = 0 ] || { echo; echo "Some downloads failed; rerun this script to resume."; exit 1; }
find . -type f ! -name SHA256SUMS -printf '%P\n' | sort | xargs -d '\n' sha256sum > SHA256SUMS
echo; du -sh . ; echo "HF bundle complete: $out"
echo "Upload:  scp -r \"$out\" dkucc:STATS-402/Voice-Privacy-Challenge-2026/"
