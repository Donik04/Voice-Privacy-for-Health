#!/bin/bash
# Extra packages for health/eval (everything else is already in the VPC environment).
# Run once on the LOGIN node (compute nodes have no internet), from the repo root:
#     bash health/eval/install_eval_deps.sh
set -e
cd "$(dirname "$0")/../.."
source env.sh
pip install "praat-parselmouth>=0.4.3" "opensmile>=2.5.0"
python - <<'EOF'
import parselmouth, opensmile
print("parselmouth", parselmouth.__version__, "(Praat", parselmouth.PRAAT_VERSION + ")")
s = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
print("opensmile ok:", len(s.feature_names), "eGeMAPS features")
EOF
# Models used by the evaluators, all already on disk after the anonymization setup:
for f in exp/asv_ssl/embedding_model.ckpt exp/asv_ssl/WavLM-Large.pt; do
  [ -s "$f" ] && echo "ok       $f" || echo "MISSING  $f   (01_download_data_model_track2.sh downloads exp/asv_ssl)"
done
w=$(ls -d exp/sttts_multi_models/whisper-large-v3/models--openai--whisper-large-v3/snapshots/*/ 2>/dev/null | head -1)
if [ -n "$w" ]; then echo "ok       Whisper: $w"
else echo "MISSING  local whisper-large-v3 (eval_wer.py will try the HF hub id openai/whisper-large-v3)"; fi
