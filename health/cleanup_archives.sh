#!/usr/bin/env bash
# Remove already-extracted archives (and leftover logs/backups) from the repo root.
#
# Every .tar.gz / .zip in the repo root (plus hidden .asr.zip / .ser.zip / exp/.asv_ssl.zip)
# is checked: it is only touched if EVERY file it contains exists on disk, either next to
# the archive or under a directory of the same top-level name somewhere in the repo.
# "*backup*" tarballs (pre-fix snapshots) and wget-log*, *.bak are not checked.
#
#   bash health/cleanup_archives.sh            # dry run: show what would happen
#   bash health/cleanup_archives.sh --apply    # MOVE them to ../_archives_<repo>/ (reversible)
#   bash health/cleanup_archives.sh --delete   # rm them (cluster is offline: no re-download!)
set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
DEST="${ARCHIVE_DEST:-$(dirname "$REPO")/_archives_$(basename "$REPO")}"
mode=dry
for a in "$@"; do
  case "$a" in
    --apply) mode=move ;;
    --delete) mode=delete ;;
    *) echo "unknown arg: $a"; exit 2 ;;
  esac
done

members() {  # list regular-file members of an archive, without leading ./
  case "$1" in
    *.tar.gz|*.tgz) tar -tzf "$1" ;;
    *.zip) if command -v unzip >/dev/null; then unzip -Z1 "$1"
           else python3 -c 'import sys,zipfile;print("\n".join(zipfile.ZipFile(sys.argv[1]).namelist()))' "$1"; fi ;;
  esac | sed 's#^\./##' | grep -v '/$' | grep -v '^$'
}

count_missing() {  # $1=base dir, stdin=member list
  local base=$1 n=0 m
  while IFS= read -r m; do [ -e "$base/$m" ] || n=$((n+1)); done
  echo "$n"
}

ok=(); skipped=()
verify() {
  local f=$1 base list total miss top cand
  base=$(dirname "$f")
  list=$(members "$f") || { skipped+=("$f (cannot list)"); return; }
  total=$(printf '%s\n' "$list" | grep -c .)
  [ "$total" -gt 0 ] || { skipped+=("$f (empty listing)"); return; }
  miss=$(printf '%s\n' "$list" | count_missing "$base")
  if [ "$miss" -ne 0 ]; then  # maybe it was extracted somewhere else (e.g. a model dir under exp/)
    top=$(printf '%s\n' "$list" | head -1 | cut -d/ -f1)
    while IFS= read -r cand; do
      [ -n "$cand" ] || continue
      local m2; m2=$(printf '%s\n' "$list" | count_missing "$(dirname "$cand")")
      if [ "$m2" -eq 0 ]; then miss=0; base="$(dirname "$cand")"; break; fi
    done < <(find "$REPO" -maxdepth 6 \( -name 'venv*' -o -name '.git' \) -prune -o -name "$top" -print 2>/dev/null)
  fi
  if [ "$miss" -eq 0 ]; then
    ok+=("$f"); printf '  OK    %-45s %6d files present under %s\n' "$f" "$total" "${base#$REPO/}"
  else
    skipped+=("$f ($miss/$total files missing)")
    printf '  KEEP  %-45s %d/%d files missing, e.g.:\n' "$f" "$miss" "$total"
    printf '%s\n' "$list" | while IFS= read -r m; do [ -e "$base/$m" ] || echo "          $m"; done | head -3
  fi
}

echo "== verifying archives in $REPO"
shopt -s nullglob
for f in ./*.tar.gz ./*.tgz ./*.zip ./.*.zip ./exp/.*.zip; do
  f=${f#./}
  case "$f" in *backup*) continue ;; esac
  verify "$f"
done
extra=()
for f in ./*backup*.tar.gz ./wget-log ./wget-log.* ./*.bak; do extra+=("${f#./}"); done
[ ${#extra[@]} -gt 0 ] && { echo "== leftovers (backups / logs, not verified)"; printf '  %s\n' "${extra[@]}"; }

targets=("${ok[@]}" "${extra[@]}")
[ ${#targets[@]} -gt 0 ] || { echo "nothing to clean"; exit 0; }
echo "== total size: $(du -ch "${targets[@]}" | tail -1 | cut -f1)"
[ ${#skipped[@]} -gt 0 ] && { echo "== kept (not fully extracted):"; printf '  %s\n' "${skipped[@]}"; }

case $mode in
  dry) echo "dry run. re-run with --apply (move to $DEST) or --delete." ;;
  move)
    for f in "${targets[@]}"; do mkdir -p "$DEST/$(dirname "$f")" && mv -n "$f" "$DEST/$f"; done
    echo "moved ${#targets[@]} files to $DEST (restore: mv them back; free space: rm -r $DEST)" ;;
  delete)
    rm -f -- "${targets[@]}"; echo "deleted ${#targets[@]} files" ;;
esac
