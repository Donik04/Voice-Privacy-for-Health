#!/bin/bash
# What has been run so far: read-only inventory of jobs, anonymized outputs, evaluation results,
# installs and raw corpora. Changes nothing (no installs, no submits, no deletes).
# From the VPC repo root on the cluster:
#     bash health/tools/inventory.sh > ~/inventory_$(date +%Y%m%d).txt 2>&1
# then copy the .txt back to the laptop.
cd "$(dirname "$0")/../.." || exit 1
sec() { echo; echo "################ $* ################"; }

sec "0. where / when"
echo "host: $(hostname)   user: $USER   date: $(date '+%F %T')"
echo "repo: $(pwd)"
git log -1 --format='git HEAD: %h %ad %s' --date=short 2>/dev/null || echo "git: not a git repo here"
df -h . 2>/dev/null | tail -1
command -v quota >/dev/null && quota -s 2>/dev/null | tail -3

sec "1. slurm jobs since 2026-10-25"
squeue -u "$USER" -o "%.10i %.9P %.40j %.8T %.10M %.20R" 2>/dev/null
echo
sacct -u "$USER" -S 2026-10-25 -X -n -P \
  --format=JobID,JobName%60,Partition,State,Start,End,Elapsed,ExitCode 2>/dev/null |
  awk -F'|' '{printf "%-9s %-45s %-13s %-14s %-19s %-9s %s\n", $1, substr($2,1,45), $3, $4, $5, $7, $8}'

sec "2. fix bundles: which ones reached this repo"
ls -l --time-style=+%F_%R *.tar.gz uploads/*.tar.gz 2>/dev/null
probe() {  # probe <bundle> <file> [string the file must contain]
  if [ ! -e "$2" ]; then printf "  %-36s MISSING  %s\n" "$1" "$2"
  elif [ -n "$3" ] && ! grep -q -- "$3" "$2" 2>/dev/null; then printf "  %-36s OLD      %s (no '%s')\n" "$1" "$2" "$3"
  else printf "  %-36s present  %s  %s\n" "$1" "$2" "$(date -r "$2" '+%F %R')"; fi
}
probe fixes_knnvc_neurovoz_b4utt_20261107 health/data/manifests/make_manifest_neurovoz.py
probe fixes_knnvc_neurovoz_b4utt_20261107 anonymization/pipelines/knnvc/knnvc_pipeline.py
probe fixes_knnvc_neurovoz_b4utt_20261107 anonymization/pipelines/nac/nac_pipeline.py mapping_level
probe fixes_eval_caveats_20261109       health/eval/asv_sanity.py
probe fixes_eval_caveats_20261109       health/eval/eval_vowel.py
probe fixes_review_20261118             anonymization/pipelines/nac/nac_pipeline.py nac_voice_mapping
[ -e health/tools/status.sh ] && echo "  health/tools/status.sh present" || echo "  health/tools/status.sh MISSING"

sec "3. installs (read-only)"
[ -e health/setup/check_installs.sh ] && timeout 300 bash health/setup/check_installs.sh 2>&1 | grep -E "^==|NO " || echo "no health/setup/check_installs.sh"
[ -f third_party/knn-vc/matcher.py ] && echo "kNN-VC: installed" || echo "kNN-VC: NOT installed"

sec "4. raw corpora + prepared datasets"
for d in ~/STATS-402/* ~/STATS-402/*/ datasets corpora data/raw; do [ -d "$d" ] && echo "dir: $d"; done | sort -u | head -30
for d in $(find ~/STATS-402 -maxdepth 3 -type d \( -iname '*torgo*' -o -iname '*saarb*' -o -iname '*svd*' \
           -o -iname '*android*' -o -iname '*italian*' -o -iname '*ipvs*' -o -iname '*neurovoz*' \) \
           -not -path '*/data/*_*' 2>/dev/null | head -40); do
  echo "  corpus dir: $d  ($(du -sh "$d" 2>/dev/null | cut -f1))"
done

sec "5. anonymized outputs per (dataset, system)"
PY=$(command -v python3 2>/dev/null || command -v python); "$PY" - <<'EOF'
import csv, os, re, glob, time
from pathlib import Path
data = Path("data")
anon_re = re.compile(r'_(mcadams(_a[0-9]+)?|sttts|BM[1-3]|B[1-5]|asrbn_.+|knnvc|resynth)$')
listing = {}
fmt = lambda t: time.strftime("%m-%d %H:%M", time.localtime(t)) if t else "-"
srcs = sorted(p.parent.name for p in data.glob("*/labels.csv")
              if not anon_re.search(p.parent.name) and not p.parent.name.startswith("warmup"))
def nlines(f):
    try:
        with open(f) as fh: return sum(1 for l in fh if l.strip())
    except OSError: return 0
print(f"{'dataset':18s} {'system':42s} {'scp':>6s} {'exist':>6s} {'wavdir':>6s} {'oldest':>12s} {'newest':>12s} note")
for ds in srcs:
    n_src = nlines(data / ds / "wav.scp")
    print(f"{ds:18s} {'(source)':42s} {n_src:6d}", flush=True)
    others = [o for o in srcs if o != ds and o.startswith(ds + "_")]
    for d in sorted(data.glob(f"{ds}_*")):
        if any(d.name.startswith(o + "_") or d.name == o for o in others): continue
        sysname = d.name[len(ds) + 1:]
        scp = d / "wav.scp"
        n = exist = 0; ts = []; orig = 0; found = []
        if scp.is_file():
            for line in open(scp):
                parts = line.split(maxsplit=1)
                if len(parts) < 2: continue
                n += 1; p = parts[1].strip()
                # existence from one directory listing per folder, not one stat per file (slow on NFS)
                folder, name = os.path.split(p)
                if folder not in listing:
                    try: listing[folder] = set(os.listdir(folder))
                    except OSError: listing[folder] = set()
                if name in listing[folder]:
                    exist += 1; found.append(p)
                if f"/data/{ds}/" in p: orig += 1
        # oldest/newest from a sample of 200 files
        step = max(1, len(found) // 200)
        for p in found[::step]:
            try: ts.append(os.path.getmtime(p))
            except OSError: pass
        try: nwav = sum(1 for f in os.listdir(d / "wav") if f.endswith(".wav"))
        except OSError: nwav = 0
        note = []
        if not scp.is_file(): note.append("NO wav.scp")
        elif n == 0: note.append("EMPTY wav.scp")
        if n and n < n_src: note.append(f"incomplete {n}/{n_src}")
        if n and exist < n: note.append(f"{n-exist} paths missing")
        if orig: note.append(f"{orig} point at ORIGINAL audio")
        if (d / ".nac_voice_mapping.json").exists(): note.append("NAC stamp")
        print(f"{'':18s} {sysname:42s} {n:6d} {exist:6d} {nwav:6d} {fmt(min(ts) if ts else 0):>12s} {fmt(max(ts) if ts else 0):>12s} {'; '.join(note)}", flush=True)
EOF
echo
echo "sttts-family audio (BM2/BM3/B3 live here, not in data/<ds>_<sys>/wav):"
for d in exp/anon_pipeline_*/anon_speech/*/; do
  [ -d "$d" ] && printf "  %-70s %6s wavs  newest %s\n" "$d" "$(ls "$d" 2>/dev/null | wc -l)" \
    "$(ls -t "$d" 2>/dev/null | head -1 | xargs -I{} date -r "$d/{}" '+%m-%d %H:%M' 2>/dev/null)"
done 2>/dev/null | head -60

sec "6. B4 (NAC): per-utterance or speaker-level?"
echo "per-utterance code shipped 2026-11-07 20:32; wavs older than that are speaker-level"
for d in data/*_B4; do
  [ -d "$d/wav" ] || continue
  old=$(find "$d/wav" -name '*.wav' ! -newermt '2026-11-07 20:32' 2>/dev/null | wc -l)
  new=$(find "$d/wav" -name '*.wav' -newermt '2026-11-07 20:32' 2>/dev/null | wc -l)
  printf "  %-35s before=%-6s after=%-6s stamp=%s\n" "$d" "$old" "$new" "$([ -f "$d/.nac_voice_mapping.json" ] && cat "$d/.nac_voice_mapping.json" | head -c 120 || echo none)"
done
for f in health/logs/*B4*; do
  [ -f "$f" ] && printf "  %-55s skipped=%s\n" "$f" "$(grep -c 'Already exists. Skipping' "$f")"
done 2>/dev/null | tail -20

sec "7. anonymization job status"
if [ -e health/tools/status.sh ]; then timeout 300 bash health/tools/status.sh anon 2>&1
else
  ls health/logs/done 2>/dev/null | sed 's/^/  DONE /'
  for cfg in configs/health/*.yaml; do n=$(basename "$cfg" .yaml)
    [ -e "health/logs/done/$n" ] || echo "  not done: $n"; done
fi
echo
echo "last lines of logs for configs without a done marker:"
for cfg in configs/health/*.yaml; do
  n=$(basename "$cfg" .yaml); [ -e "health/logs/done/$n" ] && continue
  log=$(ls -t health/logs/"$n"-*.out 2>/dev/null | head -1); [ -n "$log" ] || continue
  echo "  --- $log"; grep -v '^\s*$' "$log" | tail -4 | cut -c1-200 | sed 's/^/      /'
done

sec "8. evaluation results (exp/health_eval)"
if [ -e health/tools/status.sh ]; then timeout 300 bash health/tools/status.sh eval 2>&1; fi
echo
find exp/health_eval -maxdepth 3 -name '*.csv' -printf '%TF %TH:%TM  %p\n' 2>/dev/null | sort | tail -80
echo
echo "Whisper transcript cache (empty = the old WER=100 bug):"
for f in exp/health_eval/wer/_hyp/*/text exp/health_eval/wer/_hyp/*; do
  [ -f "$f" ] || continue
  printf "  %-70s lines=%-6s empty=%s\n" "$f" "$(wc -l < "$f")" "$(awk 'NF<2' "$f" | wc -l)"
done 2>/dev/null | sort -u | head -60
echo
ls -d exp/asv* exp/*asv* 2>/dev/null | sed 's/^/  asv dir: /'
[ -e results/health_eval/latest ] && { echo "last eval run: $(readlink -f results/health_eval/latest)"; cat results/health_eval/latest/run_info.txt 2>/dev/null | head -20; }
[ -f exp/health_eval/summary.md ] && { echo; echo "summary.md ($(date -r exp/health_eval/summary.md '+%F %R')):"; cat exp/health_eval/summary.md; }

sec "done"
