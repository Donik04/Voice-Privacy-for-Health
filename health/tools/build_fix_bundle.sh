#!/bin/bash
# Build the cumulative fix bundle for the cluster (laptop side, Git Bash). Run from the project root:
#     bash health/tools/build_fix_bundle.sh [name]          # -> uploads/<name>.tar.gz
# Contents: every VPC file changed since the cluster's git HEAD (d5c7f43), except install scripts and
# requirements files (patched in place on the cluster), plus the health/ scripts. Everything is converted to
# LF, and health/eval/CODE_MD5 is generated from the LF copies so eval.sbatch can verify them.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=${1:-fixes_cumulative_$(date +%Y%m%d)}
CLUSTER_HEAD=${CLUSTER_HEAD:-d5c7f43}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

# VPC repo files (paths are relative to the cluster repo root)
( cd Voice-Privacy-Challenge-2026 &&
  git -c core.safecrlf=false diff --name-only "$CLUSTER_HEAD" 2>/dev/null |
  grep -v -E '(^|/)(install\.sh|00_install\.sh|requirements\.txt)$' |
  while read -r f; do [ -f "$f" ] && { mkdir -p "$stage/$(dirname "$f")"; cp "$f" "$stage/$f"; }; done )

# health/ lives at the project root locally but at <repo>/health on the cluster.
# Cluster-local files (cache_env.sh, proxy_env.sh, generated configs/health) are not shipped.
health_files=(
  health/eval/*.py health/eval/*.sh health/eval/*.sbatch
  health/anon.sbatch health/anon_multi.sbatch health/submit_all.sh health/run_all.sh
  health/make_configs.py health/inventory.sh health/README.md
  health/knnvc/* health/manifests/*.py health/configs/anon_knnvc.yaml health/configs/anon_resynth.yaml
  health/tools/*.sh
)
for f in "${health_files[@]}"; do
  [ -f "$f" ] || continue
  mkdir -p "$stage/$(dirname "$f")"; cp "$f" "$stage/$f"
done

# CRLF -> LF for every shipped file
find "$stage" -type f -exec sed -i 's/\r$//' {} +

# checksum manifest, from the LF copies, with the paths eval.sbatch checks (relative to the repo root)
( cd "$stage" && md5sum health/eval/*.py health/eval/*.sh > health/eval/CODE_MD5 )

if grep -rlI $'\r' "$stage" >/dev/null; then echo "CRLF left in:"; grep -rlI $'\r' "$stage"; exit 1; fi
mkdir -p uploads
tar -C "$stage" -czf "uploads/$name.tar.gz" .
echo "wrote uploads/$name.tar.gz ($(tar -tzf "uploads/$name.tar.gz" | grep -vc '/$') files)"
tar -tzf "uploads/$name.tar.gz" | grep -v '/$' | sed 's|^\./||' > "uploads/$name.files.txt"
echo "file list: uploads/$name.files.txt"
