#!/bin/bash
# Status of your anonymization / eval jobs, with the last lines of each running job's log.
# From the repo root on the cluster:
#     bash health/cluster/jobs.sh          # queued + running jobs, last 2 log lines each
#     N=10 bash health/cluster/jobs.sh     # more log lines
#     bash health/cluster/jobs.sh done     # jobs that ended today: state, exit code, log tail for failures
cd "$(dirname "$0")/../.."
N=${N:-2}
log_of() { ls -t health/logs/*-"$1".out 2>/dev/null | head -1; }

if [ "$1" = done ]; then
  sacct -u "$USER" -X -n -S "${SINCE:-today}" -o JobID,JobName%45,State,Elapsed,ExitCode \
    | grep -Ev 'RUNNING|PENDING' | while read -r id name state el code; do
      printf '%-8s %-45s %-12s %-10s %s\n' "$id" "$name" "$state" "$el" "$code"
      if [ "$state" != COMPLETED ] && f=$(log_of "$id") && [ -n "$f" ]; then
        tail -n "$N" "$f" | sed 's/^/           | /'
      fi
    done
  echo; echo "finished configs (health/logs/done/): $(ls health/logs/done 2>/dev/null | wc -l)"
  exit 0
fi

squeue -h -u "$USER" -o "%i|%j|%T|%M|%l|%R" | sort -t'|' -k3,3r -k2,2 | while IFS='|' read -r id name state el lim why; do
  printf '%-8s %-45s %-8s %10s / %-10s %s\n' "$id" "$name" "$state" "$el" "$lim" "$([ "$state" = PENDING ] && echo "($why)")"
  if [ "$state" = RUNNING ]; then
    f=$(log_of "$id")
    if [ -n "$f" ]; then tail -n "$N" "$f" | tr '\r' '\n' | tail -n "$N" | cut -c1-150 | sed 's/^/           | /'
    else echo "           | (no log yet: health/logs/$name-$id.out)"; fi
  fi
done
echo
echo "running: $(squeue -h -u "$USER" -t R | wc -l)   pending: $(squeue -h -u "$USER" -t PD | wc -l)"
echo "estimated start of pending jobs:  squeue -u \$USER --start"
