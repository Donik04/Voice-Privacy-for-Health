#!/bin/bash
# Download the one VPC model the evaluation needs that no anonymization installer brings: the ASV model
# exp/asv_ssl (WavLM-Large + ECAPA-TDNN), used by health/eval/eval_asv.py and as the WavLM attacker features.
# The challenge's own download scripts also fetch the VPC corpora (LibriSpeech, MLS, IEMOCAP), which the
# health study does not use. From the repo root, on a machine with internet:
#     bash health/setup/download_models.sh
set -e
cd "$(dirname "$0")/../.."
model=asv_ssl
url=https://duke.app.box.com/shared/static/wo07rwi5xcgam1v6qlzfnzb536rqug14
if [ -d "exp/$model" ]; then echo "exp/$model exists, nothing to do"; exit 0; fi
mkdir -p exp
[ -f "exp/.$model.zip" ] || { wget -O "exp/$model.zip" "$url" && mv "exp/$model.zip" "exp/.$model.zip"; }
(cd exp && unzip -q ".$model.zip")
ls exp/$model
