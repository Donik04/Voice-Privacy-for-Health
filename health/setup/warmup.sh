#!/bin/bash
# Run every system on 2 utterances so that all lazily-downloaded models land in the cache.
# Needed only if compute nodes have no internet. Runs on CPU; takes a few minutes per system.
#     bash health/setup/warmup.sh androids_reading            # any dataset made by prepare_corpus.py
#     bash health/setup/warmup.sh androids_reading BM1 B5     # only some systems
set -e
cd "$(dirname "$0")/../.."
source env.sh
source health/setup/cache_env.sh
bash health/setup/use_hf_mirror.sh

src=${1:?usage: warmup.sh <dataset> [systems...]}; shift
systems=("$@"); [ ${#systems[@]} -eq 0 ] && systems=(mcadams BM1 BM2 BM3 B4 B5)

mkdir -p data/warmup
for f in wav.scp utt2spk utt2lang; do head -n 2 "data/$src/$f" > "data/warmup/$f"; done
cut -d' ' -f2 data/warmup/utt2spk | sort -u | while read -r s; do grep "^$s " "data/$src/spk2gender"; done > data/warmup/spk2gender
awk '{a[$2]=a[$2]" "$1} END{for(s in a) print s a[s]}' data/warmup/utt2spk | sort > data/warmup/spk2utt

python health/anonymize/make_configs.py warmup --systems "${systems[@]}" --no_sweep --out configs/health_warmup
for s in "${systems[@]}"; do
  echo "######## warmup: $s"
  CUDA_VISIBLE_DEVICES="" python run_anonymization.py --config "configs/health_warmup/${s}__warmup.yaml" \
    && echo "OK: $s" || echo "FAILED: $s"
done
