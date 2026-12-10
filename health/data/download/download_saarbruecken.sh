#!/bin/bash
# Run on the CLUSTER (Zenodo is reachable from DKUCC). Downloads the Saarbruecken Voice Database
# (Zenodo record 16874898, CC-BY-4.0) one zip per diagnosis: resumable, md5-checked, unzipped
# without the EGG (electroglottograph) channel, and the zip is deleted afterwards to save space.
#     bash health/data/download/download_saarbruecken.sh <dest> [category ...]
# Default categories: healthy + the largest pathology groups + Parkinson (~12 GB download).
# "all" = every per-diagnosis zip (~20 GB). data.zip (17.9 GB) duplicates them and is skipped.
# Result: <dest>/<category>/{overview.csv,<recording id>/{sentences,vowels}/*.nsp}
# Rerun to resume; finished categories are skipped.
set -e
dest=${1:?usage: download_saarbruecken.sh <dest> [category ...]}; shift || true
cats=("$@")
[ ${#cats[@]} -eq 0 ] && cats=(healthy Rekurrensparese "Hyperfunktionelle Dysphonie" \
  "Funktionelle Dysphonie" Laryngitis "Morbus Parkinson")
mkdir -p "$dest/zips"; cd "$dest"
for PY in python3 python; do "$PY" -c 'import json' 2>/dev/null && break; done

# key|url|size|md5 for each wanted zip, from the Zenodo API
list=$(curl -sfL --max-time 60 https://zenodo.org/api/records/16874898 | "$PY" -c '
import json, sys, urllib.parse
want = sys.argv[1:]; r = json.load(sys.stdin)
for f in r["files"]:
    name = f["key"][:-4] if f["key"].endswith(".zip") else f["key"]
    if name == "data": continue
    if "all" in want or name in want:
        url = "https://zenodo.org/records/16874898/files/" + urllib.parse.quote(f["key"]) + "?download=1"
        print("|".join([f["key"], url, str(f["size"]), f["checksum"].split(":")[1]]))
' "${cats[@]}" | tr -d '\r')
[ -n "$list" ] || { echo "No matching files (check the category names)"; exit 1; }
echo "$list" | awk -F'|' '{n++; s+=$3} END {printf "== Saarbruecken: %d zips, %.1f GB to download\n", n, s/1e9}'

fail=0
while IFS='|' read -r key url size md5; do
  cat=${key%.zip}; z="zips/$key"
  if [ -f "zips/$cat.done" ]; then echo "ok    $cat"; continue; fi
  echo "get   $cat ($(( size / 1048576 )) MB)"
  good=
  for round in 1 2 3; do                       # fresh download if the md5 is wrong
    for try in $(seq 1 30); do                 # resume if the connection drops
      curl -sSfL --retry 5 --retry-all-errors -C - -o "$z" "$url" && break
      [ "$(stat -c %s "$z" 2>/dev/null || echo 0)" = "$size" ] && break
      echo "   dropped at $(( $(stat -c %s "$z" 2>/dev/null || echo 0) / 1048576 )) MB, resuming ($try/30)"; sleep 5
    done
    if [ "$(md5sum "$z" | cut -d' ' -f1)" = "$md5" ]; then good=1; break; fi
    echo "   md5 mismatch, downloading again ($round/3)"; rm -f "$z"
  done
  [ -n "$good" ] || { echo "FAIL  $cat"; fail=1; continue; }
  rm -rf "$cat" && mkdir -p "$cat"
  unzip -qo "$z" -d "$cat"
  find "$cat" -name '*-egg.*' -delete          # EGG (electroglottograph) channel: not speech
  rm -f "$z" && touch "zips/$cat.done" && echo "ok    $cat ($(du -sh "$cat" | cut -f1) unpacked)"
done <<< "$list"

[ $fail = 0 ] || { echo "Some downloads failed; rerun to resume."; exit 1; }
echo "Saarbruecken ready in $dest"
