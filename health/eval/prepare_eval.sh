#!/bin/bash
# One-time preparation for the health evaluation, on the LOGIN node, from the repo root:
#     bash health/eval/prepare_eval.sh              # dirs + eval packages + plan of what will be evaluated
#     SKIP_DEPS=1 bash health/eval/prepare_eval.sh  # only re-check (no pip)
# Creates
#     health/logs/             Slurm writes health/logs/health_eval-<job>.out here (sbatch fails silently without it)
#     results/health_eval/     one folder per evaluation job, written by health/eval/eval.sbatch
#     exp/health_eval/         working outputs and feature caches of the evaluators
# Read-only otherwise: it never runs a pipeline install.sh.
set -e
cd "$(dirname "$0")/../.."
source env.sh
source health/setup/cache_env.sh

mkdir -p health/logs results/health_eval exp/health_eval
echo "dirs ok: health/logs results/health_eval exp/health_eval"

if [ -z "$SKIP_DEPS" ]; then
  echo; echo "== eval packages"
  bash health/eval/install_eval_deps.sh
else
  python -c "import parselmouth, opensmile" 2>/dev/null && echo "parselmouth + opensmile importable" \
    || echo "MISSING parselmouth/opensmile: run without SKIP_DEPS"
fi

echo; echo "== what run_eval.sh will evaluate"
python - <<'EOF'
import sys
sys.path.insert(0, "health/eval")
from common import DATA, discover_systems, read_kaldi
ds = sorted(p.parent.name for p in DATA.glob("*/labels.csv") if not p.parent.name.startswith("warmup"))
if not ds:
    sys.exit("no data/<dataset>/labels.csv: run health/data/prepare_corpus.py first")
total = 0
for d in ds:
    n = len(read_kaldi(DATA / d / "wav.scp"))
    systems = discover_systems(d)
    short = {k: len(v.wav) for k, v in systems.items() if len(v.wav) < n}
    total += len(systems)
    print(f"{d:28s} {n:6d} utts   {len(systems):2d} systems: {' '.join(systems) or '(none yet)'}")
    for k, m in short.items():
        print(f"{'':28s}   incomplete: {k} has {m}/{n} utterances (job still running or failed?)")
print(f"\n{len(ds)} datasets, {total} anonymized outputs")
EOF

echo; echo "== jobs in the queue (one GPU job at a time)"
squeue -u "$USER" -o "%.10i %.12P %.20j %.8T %.10M %R" 2>/dev/null || true
cat <<'EOF'

Next (when no anonymization job is running):
    sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/eval.sbatch
Results: results/health_eval/<date>_<job>/   (latest -> newest run)
EOF
