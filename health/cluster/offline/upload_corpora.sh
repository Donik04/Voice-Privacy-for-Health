#!/bin/bash
# Run on the LAPTOP (Git Bash) from anywhere. Copies the unzipped corpora in datasets/corpora/
# to the cluster in ONE ssh connection (one password / 2FA prompt): a single tar stream is
# unpacked into a temporary folder there, swapped into place, and file counts and sizes are checked.
#
#     bash health/cluster/offline/upload_corpora.sh                          # Androids-Corpus + Italian-PVS
#     bash health/cluster/offline/upload_corpora.sh Italian-PVS              # just one (e.g. to redo it)
#
# Settings (environment variables):
#   HOST     ssh host alias (default dkucc)
#   REMOTE   corpora folder on the cluster, relative to the cluster home
#            (default STATS-402/Voice-Privacy-Challenge-2026/datasets/corpora)
set -e
here="$(cd "$(dirname "$0")/../../.." && pwd)"
local_dir="$here/datasets/corpora"
HOST=${HOST:-dkucc}
REMOTE=${REMOTE:-STATS-402/Voice-Privacy-Challenge-2026/datasets/corpora}
corpora=("$@"); [ ${#corpora[@]} -eq 0 ] && corpora=(Androids-Corpus Italian-PVS)

# "<file count> <total bytes>", ignoring macOS junk (._* and .DS_Store).
stats='find . -type f ! -name "._*" ! -name .DS_Store -printf "%s\n" | awk "{n++; s+=\$1} END {print n+0, s+0}"'

declare -A want
total=0
for c in "${corpora[@]}"; do
  [ -d "$local_dir/$c" ] || { echo "!! $local_dir/$c not found"; exit 1; }
  want[$c]=$(cd "$local_dir/$c" && eval "$stats")
  total=$(( total + ${want[$c]#* } ))
  echo "$c: ${want[$c]} (files bytes)"
done
echo "Uploading ~$(( total / 1048576 )) MB to $HOST:$REMOTE (one login) ..."

# Runs on the cluster: unpack into .partial, then replace each corpus and print its stats.
remote="set -e; mkdir -p '$REMOTE'; cd '$REMOTE'; rm -rf .partial; mkdir .partial
tar -C .partial -xf -
for c in ${corpora[*]}; do rm -rf \"\$c\"; mv \".partial/\$c\" \"\$c\"; echo \"STATS \$c \$(cd \"\$c\" && $stats)\"; done
rmdir .partial"

out=$(tar -C "$local_dir" --exclude='._*' --exclude=.DS_Store -cf - "${corpora[@]}" \
        | ssh -o ServerAliveInterval=30 "$HOST" "$remote")

echo
fail=0
for c in "${corpora[@]}"; do
  have=$(printf '%s\n' "$out" | sed -n "s/^STATS $c //p")
  if [ "${want[$c]}" = "$have" ]; then echo "OK  $c: $have"
  else echo "!!  $c: local ${want[$c]}, cluster ${have:-missing}"; fail=1; fi
done
[ $fail = 0 ] || { echo "Upload incomplete: rerun this script (optionally with just the failed corpus)."; exit 1; }

echo; echo "Done. On the cluster:"
echo "   cd ~/${REMOTE%/datasets/corpora}"
echo "   ANDROIDS_DIR=\$PWD/datasets/corpora/Androids-Corpus WARMUP=1 bash health/anonymize/run_all.sh"
