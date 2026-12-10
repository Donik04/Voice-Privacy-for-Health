#!/bin/bash
# Download and unpack the TORGO dysarthric speech database (English; CP/ALS dysarthria vs. controls).
# Page: https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html
# Archives: F (dysarthric female, 1.1 GB), FC (female controls, 2.5 GB),
#           M (dysarthric male, 2.5 GB),   MC (male controls, 3.4 GB)   -> ~9.6 GB total, more once unpacked.
# Cite: Rudzicz, Namasivayam & Wolff (2012), Language Resources and Evaluation 46(4).
#
# Usage (login node; resumes if interrupted):
#     bash health/data/download/download_torgo.sh /path/to/scratch/corpora/TORGO
set -e
dest=${1:?usage: download_torgo.sh <destination dir>}
base=https://www.cs.toronto.edu/~complingweb/data/TORGO
declare -A size=([F]=1139746435 [FC]=2532029976 [M]=2506634222 [MC]=3398783713)

mkdir -p "$dest"
cd "$dest"
for part in F FC M MC; do
  f=$part.tar.bz2
  # archives unpack flat (F01/, FC01/, ...), so the .done marker is the only reliable check
  if [ -f ".done-$part" ]; then echo "$part already unpacked"; continue; fi
  echo "== $f"
  if [ "$(stat -c %s "$f" 2>/dev/null)" = "${size[$part]}" ]; then
    echo "   already downloaded, skipping wget"
  else
    wget -c --tries=5 --timeout=60 "$base/$f"
  fi
  got=$(stat -c %s "$f")
  if [ "$got" != "${size[$part]}" ]; then
    echo "ERROR: $f is $got bytes, expected ${size[$part]} (incomplete download; rerun to resume)"; exit 1
  fi
  echo "   unpacking $f"
  if command -v lbzip2 >/dev/null; then tar -I lbzip2 -xf "$f"
  elif command -v pbzip2 >/dev/null; then tar -I pbzip2 -xf "$f"
  else tar -xjf "$f"; fi
  touch ".done-$part"
done
echo "TORGO ready in $dest  (you may delete the .tar.bz2 files to save ~9.6 GB)"
ls -d "$dest"/*/
