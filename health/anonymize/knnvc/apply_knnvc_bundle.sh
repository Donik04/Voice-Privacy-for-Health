#!/bin/bash
# Run on the CLUSTER from the repo root, after uploading the folder made by
# health/cluster/offline/build_knnvc_bundle.sh on the laptop. Installs kNN-VC (code + WavLM-Large + prematched
# HiFi-GAN) for the knnvc and resynth systems, unpacks the LibriSpeech dev-clean target speakers and
# builds the target pool. No pip installs: kNN-VC only needs torch, torchaudio, numpy (already in venv).
# Safe to rerun.
#     bash health/anonymize/knnvc/apply_knnvc_bundle.sh offline_knnvc
set -e
cd "$(dirname "$0")/../../.."
B=$(cd "${1:-offline_knnvc}" && pwd)
DATA_DIR=${DATA_DIR:-$PWD/datasets}

echo "== checking checksums of $B"
[ -f "$B/SHA256SUMS" ] || { echo "STOP: $B/SHA256SUMS missing: the upload is incomplete, upload it again"; exit 1; }
bad=$(cd "$B" && sha256sum -c SHA256SUMS 2>/dev/null | grep -v ': OK$' | sed 's/: .*//' || true)
if [ -n "$bad" ]; then
  echo "STOP: missing or incomplete (upload cut off), nothing changed:"
  for f in $bad; do echo "   scp uploads/$(basename "$B")/$f dkucc:STATS-402/Voice-Privacy-Challenge-2026/$(basename "$B")/"; done
  exit 1
fi
echo "   all $(wc -l < "$B/SHA256SUMS") files intact"

echo "== code -> third_party/knn-vc"
rm -rf third_party/knn-vc && mkdir -p third_party/knn-vc
tar -xzf "$B/knn-vc.tar.gz" --strip-components=1 -C third_party/knn-vc
echo "== models -> exp/knnvc_models"
mkdir -p exp/knnvc_models
cp -f "$B/WavLM-Large.pt" "$B/prematch_g_02500000.pt" exp/knnvc_models/

if [ -f "$DATA_DIR/corpora/LibriSpeech/dev-clean/.done" ]; then
  echo "== LibriSpeech dev-clean already unpacked"
else
  echo "== LibriSpeech dev-clean -> $DATA_DIR/corpora/LibriSpeech"
  mkdir -p "$DATA_DIR/corpora"
  tar -xzf "$B/dev-clean.tar.gz" -C "$DATA_DIR/corpora"
  touch "$DATA_DIR/corpora/LibriSpeech/dev-clean/.done"
fi

echo "== target pool"
source env.sh
python health/anonymize/knnvc/make_target_pool.py --librispeech "$DATA_DIR/corpora/LibriSpeech/dev-clean" \
  --out exp/knnvc_targets/pool.csv
rm -rf exp/knnvc_targets/feats   # matching sets are recomputed for the new pool on first use

echo "== import check"
python - <<'EOF'
import sys, torch
sys.path.insert(0, 'third_party/knn-vc')
from wavlm.WavLM import WavLM, WavLMConfig   # noqa: F401
from hifigan.models import Generator          # noqa: F401
from matcher import KNeighborsVC              # noqa: F401
ck = torch.load('exp/knnvc_models/prematch_g_02500000.pt', map_location='cpu', weights_only=False)
assert 'generator' in ck, 'prematched HiFi-GAN checkpoint has no generator weights'
print('   kNN-VC code and checkpoints OK')
EOF
echo "done. Configs:  python health/anonymize/make_configs.py <datasets> --systems knnvc resynth"
