#!/bin/bash
# One-page status: which anonymizer configs are done / running / failed / not run, and which
# (dataset, system) pairs each evaluator has results for.
# From the repo root on the cluster:
#     bash health/cluster/status.sh            # both parts
#     bash health/cluster/status.sh anon       # anonymization only
#     bash health/cluster/status.sh eval       # evaluation only
cd "$(dirname "$0")/../.."
part=${1:-all}
# anon_suffix values of every system (configs/track*/anon_*.yaml, health/anonymize/configs/, McAdams sweep)
export ANON_RE='_(mcadams(_a[0-9]+)?|sttts|BM[1-3]|B4|asrbn_.+|knnvc|resynth)$'

if [ "$part" != eval ]; then
  echo "================ anonymization (configs/health/*.yaml) ================"
  q=$(command -v squeue >/dev/null && squeue -h -u "$USER" -o "%j|%T|%i" 2>/dev/null)
  # jobs of health/anonymize/anon.sbatch (named anon_multi before 2026-12-10): jobid|state|name
  multi=$(printf '%s\n' "$q" | awk -F'|' '$1=="anon" || $1=="anon_multi" {print $3"|"$2"|"$1}')
  # configs a queued/running anon job has not started yet: its "todo:" log line, else its sbatch submit line
  waiting=$(printf '%s\n' "$multi" | while IFS='|' read -r id state job; do
    [ -n "$id" ] || continue
    names=$(sed -n 's/^todo: //p' "health/logs/$job-$id.out" 2>/dev/null)
    [ -n "$names" ] || names=$(sacct -j "$id" -X -n -P -o SubmitLine 2>/dev/null | grep -o '[^ /]*__[^ /]*\.yaml' | sed 's/\.yaml$//')
    for n in $names; do echo "$n|$id"; done
  done)
  for cfg in configs/health/*.yaml; do
    [ -e "$cfg" ] || { echo "no configs in configs/health/ (run health/anonymize/make_configs.py)"; break; }
    name=$(basename "$cfg" .yaml)
    st=$(printf '%s\n' "$q" | awk -F'|' -v n="$name" '$1==n {print $2; exit}')
    log=$(ls -t health/logs/"$name"-*.out 2>/dev/null | head -1)
    # a config inside a queued/running anon job writes health/logs/<config>-<that job id>.out
    lid=${log##*-}; lid=${lid%.out}
    [ -z "$st" ] && [ -n "$log" ] && st=$(printf '%s\n' "$multi" | awk -F'|' -v i="$lid" '$1==i {print $2; exit}')
    # ...unless it already ended with an error inside that still-running job
    [ -n "$st" ] && cat health/logs/anon*-"$lid".out 2>/dev/null | grep -qE "end +$name .*exit=[1-9]" && st=
    if [ -z "$st" ] && [ ! -e "health/logs/done/$name" ]; then
      wid=$(printf '%s\n' "$waiting" | awk -F'|' -v n="$name" '$1==n {print $2; exit}')
      # a config that already has a log from that job has started (and ended, since st is empty)
      [ -n "$wid" ] && [ "$wid" != "$lid" ] && { st=QUEUED; log="(waits its turn in anon job $wid)"; }
    fi
    if [ -e "health/logs/done/$name" ]; then s="DONE"; log=
    elif [ -n "$st" ]; then s="$st"
    elif [ -n "$log" ]; then s="FAILED"
    else s="NOT_RUN"; fi
    printf '%-9s %-45s %s\n' "$s" "$name" "$log"
  done | sort -k1,1 -k2,2
  # done markers whose config is no longer in configs/health/ (regenerated or deleted configs)
  for m in health/logs/done/*; do
    [ -e "$m" ] || continue
    n=$(basename "$m")
    [ -e "configs/health/$n.yaml" ] || printf '%-9s %-45s %s\n' "DONE" "$n" "(config no longer in configs/health/)"
  done | sort -k2,2
  echo
  # systems run_all.sh would configure that have no config and no done marker at all
  for ds in $(ls -d data/*/ 2>/dev/null | xargs -n1 basename); do
    [ -f "data/$ds/labels.csv" ] && [[ $ds != warmup* ]] || continue
    # anonymized outputs (data/<source>_<anon_suffix>/) carry a copy of labels.csv: not sources
    [[ $ds =~ $ANON_RE ]] && continue
    case $ds in *_word|*_vowel|*_ddk) exp="mcadams BM1 B4 B5" ;; *) exp="mcadams BM1 BM2 BM3 B4 B5" ;; esac
    [[ $ds == torgo_sentence || $ds == androids_* ]] && exp="$exp B3"
    [ -f third_party/knn-vc/matcher.py ] && exp="$exp knnvc resynth"
    for s in $exp; do
      n="${s}__$ds"
      [ -e "configs/health/$n.yaml" ] || [ -e "health/logs/done/$n" ] || printf '%-9s %-45s %s\n' "NO_CONFIG" "$n" "(never configured: python health/anonymize/make_configs.py $ds --systems $s)"
    done
  done
  [ -f third_party/knn-vc/matcher.py ] || echo "(kNN-VC not installed: knnvc / resynth not expected yet; see health/anonymize/knnvc/apply_knnvc_bundle.sh)"
  echo
  total=$(ls configs/health/*.yaml 2>/dev/null | wc -l)
  done_n=$(ls health/logs/done 2>/dev/null | wc -l)
  echo "configs: $total   done markers: $done_n   (FAILED = has a log but no done marker and not queued:"
  echo "         read its log; resubmit with bash health/anonymize/submit_all.sh '<name>')"
  echo
fi

if [ "$part" != anon ]; then
  echo "================ evaluation (exp/health_eval/) ================"
  python - <<'EOF'
from pathlib import Path
import csv, os, re
anon_re = re.compile(os.environ["ANON_RE"])
data, exp = Path("data"), Path("exp/health_eval")
# evaluator -> (result file, column holding the system name)
evs = {"checks": "summary.csv", "markers": "agreement.csv", "wer": "summary.csv",
       "diagnosis": "summary.csv", "asv": "results.csv"}
def systems_in(ev, ds):
    fs = list((exp / ev).glob(f"{ds}/{evs[ev]}")) + list((exp / ev).glob(f"{ds}__enroll_*/{evs[ev]}"))
    out = set()
    for f in fs:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                for k in ("system", "anon_system", "condition_system"):
                    if r.get(k):
                        out.add(r[k])
    return out
datasets = sorted(p.parent.name for p in data.glob("*/labels.csv") if not p.parent.name.startswith("warmup") and not anon_re.search(p.parent.name))
if not datasets:
    print("no data/<dataset>/labels.csv found")
for ds in datasets:
    syss = sorted(d.name[len(ds) + 1:] for d in data.glob(f"{ds}_*") if (d / "wav.scp").is_file()
                  and not any(d.name.startswith(o + "_") for o in datasets if o != ds and o.startswith(ds + "_")))
    have = {ev: systems_in(ev, ds) for ev in evs}
    print(f"\n{ds}")
    print(f"  {'system':45s} " + " ".join(f"{ev:9s}" for ev in evs))
    for s in syss:
        print(f"  {s:45s} " + " ".join(f"{'yes' if s in have[ev] else '-':9s}" for ev in evs))
summ = exp / "summary.md"
print(f"\nfull table: {summ}" if summ.exists() else "\nno exp/health_eval/summary.md yet (run the summary step)")
latest = Path("results/health_eval/latest")
if latest.exists():
    print(f"last eval job: {latest.resolve()}  (run.log, run_info.txt)")
EOF
fi
