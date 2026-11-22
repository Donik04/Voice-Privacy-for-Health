#!/bin/bash
# Where the disk space went. Run on the cluster from the repo root:
#     bash health/disk_report.sh
# Read-only: prints sizes and what is safe to delete, deletes nothing.
cd "$(dirname "$0")/.."
sz() { du -sh "$@" 2>/dev/null | sort -rh; }

echo "== quota / free space"
quota -s 2>/dev/null || echo "   (quota command not available)"
df -h "$HOME" "$PWD" /tmp ${TMPDIR:+"$TMPDIR"} 2>/dev/null | awk 'NR==1 || !seen[$0]++'
echo
echo "== other filesystems you may be able to use (scratch / work / project space)"
df -h 2>/dev/null | grep -iE "scratch|work|project|group|data" | grep -v "^tmpfs" || echo "   none found by name"
for d in /work/$USER /scratch/$USER /hpc/group /datacommons; do [ -d "$d" ] && echo "   exists: $d"; done

echo
echo "== this repo, biggest items"
sz datasets/corpora/* datasets/wav16k data exp .cache/* .micromamba/pkgs venv venv_* third_party \
   offline offline_hf uploads 2>/dev/null | head -25

echo
echo "== safe to delete (re-creatable or already used)"
t=$(ls datasets/corpora/TORGO/*.tar.bz2 2>/dev/null)
[ -n "$t" ] && echo "   $(du -ch $t | tail -1 | cut -f1)  TORGO .tar.bz2 archives (unpacked, .done-* markers present):  rm datasets/corpora/TORGO/*.tar.bz2"
[ -d .cache/pip ] && echo "   $(du -sh .cache/pip | cut -f1)  pip download cache:  rm -rf .cache/pip"
[ -d .micromamba/pkgs ] && echo "   $(du -sh .micromamba/pkgs | cut -f1)  micromamba package cache:  .micromamba/micromamba clean -a -y"
for b in offline offline_hf; do
  [ -d "$b" ] && echo "   $(du -sh $b | cut -f1)  $b/ bundle, already copied into place by apply_*_bundle.sh (keep only if you may re-apply it):  rm -rf $b"
done
[ -d data/warmup ] && echo "   $(du -sh data/warmup* 2>/dev/null | awk '{s=s" "$1} END{print s}')  warm-up test outputs:  rm -rf data/warmup data/warmup_*"
mine=$(find /tmp -maxdepth 1 -user "$USER" 2>/dev/null | grep -v '^/tmp$')
[ -n "$mine" ] && echo "   $(du -csh $mine 2>/dev/null | tail -1 | cut -f1)  your leftovers in /tmp (failed pip builds):  find /tmp -maxdepth 1 -user \$USER -name 'pip-*' -exec rm -rf {} +"
echo
echo "NOT safe: datasets/corpora (originals), data/<dataset> and data/<dataset>_<system> (results), exp/ (models), venv*"
