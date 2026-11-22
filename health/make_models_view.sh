#!/bin/bash
# Creates <repo>/models/: one folder with shortcuts (symlinks) to every anonymization model.
# The real files stay where the VPC code expects them (exp/, .cache/), so nothing breaks.
# Deleting models/ only removes the shortcuts, never the models.
#     bash health/make_models_view.sh
cd "$(dirname "$0")/.."
repo=$PWD
mkdir -p models
link() {  # link <name in models/> <real path>
  [ -e "$2" ] || { echo "   (not there yet) $1 -> $2"; return; }
  ln -sfn "$repo/$2" "models/$1" && echo "   models/$1 -> $2"
}
link BM1_ssl                 exp/ssl_models
link B3_sttts                exp/sttts_models
link BM2_BM3_sttts_multi     exp/sttts_multi_models
link B4_nac_bark             exp/nac_models
link B4_nac_speaker_mappings exp/nac_mappings
link B4_nac_hubert           .cache/huggingface/hub/models--facebook--hubert-base-ls960
link B5_asrbn_code           .cache/torch/hub/deep-privacy_SA-toolkit_master
link B5_asrbn_weights        .cache/torch/hub/checkpoints
link vad_silero              .cache/torch/hub/snakers4_silero-vad_master
du -shL models/* 2>/dev/null
