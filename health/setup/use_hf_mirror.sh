#!/bin/bash
# DKUCC cannot reach huggingface.co but can reach the public mirror https://hf-mirror.com.
# Code that uses huggingface_hub / transformers follows HF_ENDPOINT (set in cache_env.sh);
# this script rewrites the few places that hard-code huggingface.co URLs.
# Idempotent; install_all_anonymizers.sh and warmup.sh call it automatically.
# Undo: git checkout anonymization/pipelines/sttts_multi/install.sh  (NAC: reinstall it)
cd "$(dirname "$0")/../.."
targets=(
  anonymization/pipelines/sttts_multi/install.sh                        # BM2/BM3: iso_lookup.json
  anonymization/modules/nac/coqui_tts/TTS/tts/configs/bark_config.py    # B4: Bark checkpoints (exists after NAC install)
)
for f in "${targets[@]}"; do
  if [ -f "$f" ] && grep -q "https://huggingface.co/" "$f"; then
    sed -i 's#https://huggingface.co/#https://hf-mirror.com/#g' "$f"
    echo "hf-mirror: patched $f"
  fi
done
exit 0
