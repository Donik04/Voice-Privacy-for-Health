#!/bin/bash
# Run on the LAPTOP (Git Bash). Downloads what the kNN-VC anonymizer and the resynthesis-only control need
# (GitHub + OpenSLR, which DKUCC cannot reach) into one folder, ready to upload. Resumable: rerun to continue.
#     bash health/cluster/offline/build_knnvc_bundle.sh                 # -> uploads/offline_knnvc/  (~1.7 GB)
# Then:  scp -r uploads/offline_knnvc dkucc:STATS-402/Voice-Privacy-Challenge-2026/
# and on the cluster:  bash health/anonymize/knnvc/apply_knnvc_bundle.sh offline_knnvc
set -e
here="$(cd "$(dirname "$0")/../../.." && pwd)"
out="${1:-$here/uploads/offline_knnvc}"
mkdir -p "$out"
cd "$out"

# name | expected bytes (empty = unknown) | url
assets=(
  "knn-vc.tar.gz||https://codeload.github.com/bshall/knn-vc/tar.gz/c616845c4e309e24d5927f15adbdf277a3d65358"
  "WavLM-Large.pt|1261965425|https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt"
  "prematch_g_02500000.pt|66214643|https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt"
  # kNN-VC target speakers: LibriSpeech dev-clean, 40 speakers (20 F / 20 M) with ~8 min each
  "dev-clean.tar.gz|337926286|https://www.openslr.org/resources/12/dev-clean.tar.gz"
)

fail=0
for a in "${assets[@]}"; do
  IFS='|' read -r name size url <<< "$a"
  have=$( [ -f "$name" ] && stat -c %s "$name" || echo 0 )
  if [ -n "$size" ] && [ "$have" = "$size" ]; then echo "ok    $name"; continue; fi
  if [ -z "$size" ] && [ -f "$name.done" ]; then echo "ok    $name"; continue; fi
  echo "get   $name"
  if [ -n "$size" ]; then
    curl -fL --retry 20 --retry-delay 5 --retry-all-errors -C - -o "$name" "$url" || { echo "FAIL  $name"; fail=1; continue; }
    got=$(stat -c %s "$name")
    [ "$got" = "$size" ] || { echo "FAIL  $name: $got bytes, expected $size"; fail=1; continue; }
  else
    curl -fL --retry 5 --retry-delay 5 -o "$name.part" "$url" || { echo "FAIL  $name"; fail=1; continue; }
    tar -tzf "$name.part" > /dev/null || { echo "FAIL  $name: corrupt archive"; fail=1; continue; }
    mv "$name.part" "$name"; touch "$name.done"
  fi
  echo "ok    $name"
done

[ $fail = 0 ] || { echo; echo "Some downloads failed; rerun this script to resume."; exit 1; }
sha256sum $(for a in "${assets[@]}"; do echo "${a%%|*}"; done) > SHA256SUMS
echo "bundle ready: $out"
