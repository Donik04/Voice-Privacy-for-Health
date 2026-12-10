#!/bin/bash
# Install every VPC 2026 anonymization pipeline and download its models.
# Run ONCE on the LOGIN node (it needs internet), from the repo root, after ./00_install.sh:
#     bash health/setup/install_all_anonymizers.sh            # BM1, B5, B4, BM2/BM3, B3 (English, for TORGO)
#     bash health/setup/install_all_anonymizers.sh ssl        # just one pipeline
# Pipeline folder -> system: ssl=BM1  asrbn=B5  nac=B4  sttts_multi=BM2/BM3  sttts=B3  (McAdams needs nothing)
set -e
cd "$(dirname "$0")/../.."
source env.sh
source health/setup/cache_env.sh

echo "== Connectivity (000 = blocked) =="
for u in https://github.com https://huggingface.co https://duke.app.box.com https://www.cs.toronto.edu \
         https://dl.fbaipublicfiles.com https://download.pytorch.org https://pypi.org https://conda.anaconda.org; do
  printf "  %-34s %s\n" "$u" "$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$u" || true)"
done

bash health/setup/use_hf_mirror.sh

pipelines=("$@")
[ ${#pipelines[@]} -eq 0 ] && pipelines=(ssl asrbn nac sttts_multi sttts)

for p in "${pipelines[@]}"; do
  echo
  echo "################ installing: $p ################"
  if bash "anonymization/pipelines/$p/install.sh"; then
    echo "OK: $p"
  else
    echo "FAILED: $p  (see the error above; the other pipelines continue)"
  fi
done

echo
echo "Some models (B5 ASR-BN, Whisper for BM2/BM3, NAC) are only fetched on first use."
echo "If compute nodes have no internet, run:  bash health/setup/warmup.sh <dataset>  on the login node."
