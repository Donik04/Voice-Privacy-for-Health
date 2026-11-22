#!/bin/bash
# Sync code from the laptop to the cluster in ONE ssh connection (one password / 2FA prompt).
# Run on the LAPTOP (Git Bash), from anywhere.
#
#   bash health/tools/push_to_cluster.sh                     # all of health/ (only changed files are written)
#   bash health/tools/push_to_cluster.sh health/jobs.sh ...  # just these files / folders (repo-relative)
#
# On the cluster each file is compared with the copy already there: identical files are left alone,
# new ones are added, changed ones are replaced and the old copy is kept in health/.push_backup/<time>/.
# Generated things (logs, diagnostics, manifest CSVs, __pycache__) are never sent.
# Settings: HOST (default dkucc), REMOTE (default STATS-402/Voice-Privacy-Challenge-2026, relative to ~).
set -e
cd "$(dirname "$0")/../.."
HOST=${HOST:-dkucc}
REMOTE=${REMOTE:-STATS-402/Voice-Privacy-Challenge-2026}

paths=("$@"); [ ${#paths[@]} -gt 0 ] || paths=(health)
for p in "${paths[@]}"; do [ -e "$p" ] || { echo "missing locally: $p"; exit 1; }; done
excl=(--exclude=__pycache__ --exclude='*.pyc' --exclude=.push_backup
      --exclude=health/logs --exclude=health/diagnostics --exclude='health/manifests/*.csv'
      --exclude='health/manifests/*.txt')

# local checksums of exactly what goes into the tar
declare -A want
while read -r f; do want[$f]=$(md5sum "$f" | cut -d' ' -f1)
done < <(tar "${excl[@]}" -cf - "${paths[@]}" | tar -tf - | grep -v '/$')
echo "Sending ${#want[@]} files to $HOST:$REMOTE (one login) ..."

# runs on the cluster: unpack to a temp dir, then install only what differs
read -r -d '' remote <<'EOF' || true
set -e
cd ~/"$REMOTE"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
tar -C "$tmp" -xf -
bk=health/.push_backup/$(date +%Y%m%d-%H%M%S)
(cd "$tmp" && find . -type f | sed 's#^\./##') | while read -r f; do
  if [ ! -e "$f" ]; then st=new
  elif cmp -s "$tmp/$f" "$f"; then st=same
  else st=updated; mkdir -p "$bk/$(dirname "$f")"; cp -p "$f" "$bk/$f"
  fi
  [ $st = same ] || { mkdir -p "$(dirname "$f")"; cp "$tmp/$f" "$f"; }
  echo "RES $st $(md5sum < "$f" | cut -d' ' -f1) $f"
done
if [ -d "$bk" ]; then echo "BACKUP $bk"; fi
EOF

res=$(tar "${excl[@]}" -cf - "${paths[@]}" | ssh -o ServerAliveInterval=30 "$HOST" "REMOTE='$REMOTE'; $remote")

echo
fail=0; declare -A n
while read -r tag st sum f; do
  [ "$tag" = RES ] || continue
  n[$st]=$(( ${n[$st]:-0} + 1 ))
  [ "$sum" = "${want[$f]}" ] || { echo "  MISMATCH  $f"; fail=1; }
  case $st in
    new)      echo "  new       $f" ;;
    updated)  echo "  updated   $f" ;;
  esac
done <<< "$res"
got=$(grep -c '^RES ' <<< "$res" || true)
[ "$got" = "${#want[@]}" ] || { echo "  only $got of ${#want[@]} files confirmed"; fail=1; }
echo "new ${n[new]:-0}, updated ${n[updated]:-0}, unchanged ${n[same]:-0}"
b=$(sed -n 's/^BACKUP //p' <<< "$res")
if [ -n "$b" ]; then echo "previous versions of the updated files: ~/$REMOTE/$b"; fi
if [ $fail = 0 ]; then echo "OK: cluster matches the laptop"; else echo "Some files did not arrive intact: rerun."; exit 1; fi
