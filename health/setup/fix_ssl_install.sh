#!/bin/bash
# Install BM1's Python libraries (fairseq) against the torch already in the main venv.
# Why not plain `pip install`:
#   * with build isolation pip downloads a private newest torch + CUDA 13 (several GB) just to build
#     fairseq, which filled the login node's /tmp;
#   * without build isolation, pip's hand-over of pre-built metadata to setuptools fails for fairseq
#     ("No such file or directory: .../pip-modern-metadata-.../fairseq-0.12.3.dist-info").
# So: build the wheel with `python -m build --no-isolation` (no metadata hand-over), then pip-install
# that wheel. Fallback if that also fails: compile in place and put the source folder on the path.
# Run on the LOGIN node from the repo root (needs PyPI for fairseq's small dependencies;
# source health/cluster/offline/proxy_env.sh first if PyPI is blocked):
#     bash health/setup/fix_ssl_install.sh
set -e
cd "$(dirname "$0")/../.."
source env.sh
source health/setup/cache_env.sh
req=anonymization/pipelines/ssl/requirements.txt
src=third_party/fairseq
echo "temp dir: ${TMPDIR:-/tmp}"
python -c "import torch, numpy; print('venv torch', torch.__version__, '| numpy', numpy.__version__)"
torch_before=$(python -c "import torch; print(torch.__version__)")

# build tools (installed only if missing; nothing is upgraded)
python -c "import Cython, wheel" 2>/dev/null || pip3 install --no-cache-dir cython wheel
python -c "import build" 2>/dev/null || pip3 install --no-cache-dir build

out="${TMPDIR:-/tmp}/fairseq-wheel"; rm -rf "$out"
if python -c "import fairseq" 2>/dev/null; then
  echo "== fairseq already importable: not rebuilding"
elif echo "== fairseq: build a wheel against the venv's torch" && python -m build --no-isolation --skip-dependency-check --wheel --outdir "$out" "$src" \
   && ls "$out"/fairseq-*.whl >/dev/null 2>&1; then
  pip3 install --no-cache-dir "$out"/fairseq-*.whl
else
  echo "== wheel build failed: compiling fairseq in place instead"
  (cd "$src" && python setup.py build_ext --inplace)
  site=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  echo "$PWD/$src" > "$site/fairseq-local.pth" && echo "   added $PWD/$src to the path ($site/fairseq-local.pth)"
  pip3 install --no-cache-dir cffi "hydra-core>=1.3.2" omegaconf regex "sacrebleu>=1.4.12" tqdm bitarray \
    scikit-learn packaging
fi

echo "== the other SSL requirements"
others=$(grep -vE '^\s*(#|$)' "$req" | grep -v fairseq || true)
[ -z "$others" ] || pip3 install --no-cache-dir $others

python -c "import fairseq, torch; print('fairseq', fairseq.__version__, '| torch', torch.__version__)"

# run_anonymization.py checks requirements.txt by package NAME (utils/dependencies.py). A bare path
# line (what apply_offline_bundle.sh used to write) is reported as missing even when installed.
sed -i -E "s#^(/|git\+).*fairseq.*\$#fairseq @ file://$PWD/$src#" "$req"
echo "requirements.txt fairseq line: $(grep fairseq "$req")"
# the in-place fallback has no package metadata; give it a minimal record so the name check finds it
if ! python -c "from importlib.metadata import version; version('fairseq')" 2>/dev/null; then
  site=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  v=$(python -c "import fairseq; print(fairseq.__version__)")
  mkdir -p "$site/fairseq-$v.dist-info"
  printf 'Metadata-Version: 2.1\nName: fairseq\nVersion: %s\n' "$v" > "$site/fairseq-$v.dist-info/METADATA"
  echo "local" > "$site/fairseq-$v.dist-info/INSTALLER"
  echo "   registered fairseq $v metadata for the in-place build"
fi
# the exact check run_anonymization.py does before BM1
python -c "from utils.dependencies import check_dependencies as c; c('$req'); print('dependency check: OK')"
torch_after=$(python -c "import torch; print(torch.__version__)")
[ "$torch_before" = "$torch_after" ] || echo "WARNING: torch changed from $torch_before to $torch_after"
touch .done-ssl-requirements      # tells ssl/install.sh the libraries are in place
[ -d exp/ssl_models ] && echo "models: exp/ssl_models present ($(du -sh exp/ssl_models | cut -f1))" \
  || echo "WARNING: exp/ssl_models missing: re-run health/cluster/offline/apply_offline_bundle.sh offline"
echo "OK: BM1 libraries installed. Next: bash health/setup/warmup.sh torgo_sentence BM1"
