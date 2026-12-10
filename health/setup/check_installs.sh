#!/bin/bash
# What is actually installed for each anonymizer on THIS machine (read-only, changes nothing).
# The pipelines decide whether to (re)install from marker files (.done-*): a missing marker makes
# run_anonymization.py run that pipeline's install.sh, even if the packages are there.
# From the repo root:
#     bash health/setup/check_installs.sh
cd "$(dirname "$0")/../.."
source env.sh >/dev/null 2>&1
source health/setup/cache_env.sh
ok()  { printf "   %-4s %s\n" "$1" "$2"; }
mark() { [ -f "$1" ] && ok yes "marker $1" || ok NO "marker $1"; }
dir()  { [ -e "$1" ] && ok yes "$1 ($(du -sh "$1" 2>/dev/null | cut -f1))" || ok NO "$1"; }
imp()  {  # imp <python> <module> [label]
  local v; v=$("$1" -c "import $2 as m; print(getattr(m, '__version__', 'ok'))" 2>/dev/null | tail -1)
  [ -n "$v" ] && ok yes "import $2 ($v) in ${3:-main venv}" || ok NO "import $2 in ${3:-main venv}"
}
PY=$(command -v python)

echo "== McAdams (mcadams): nothing to install"
echo
echo "== BM1 (ssl, main venv)"
mark .done-ssl-requirements; imp "$PY" fairseq; imp "$PY" amfm_decompy; dir exp/ssl_models
echo
echo "== B5 (asrbn, main venv)"
mark .done-asrbn-requirements; imp "$PY" torchaudio; imp "$PY" configargparse
dir .cache/torch/hub/deep-privacy_SA-toolkit_master
dir .cache/torch/hub/checkpoints/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt
echo
echo "== B4 (nac, main venv)"
mark .done-nac-requirements; imp "$PY" TTS; dir anonymization/modules/nac/coqui_tts; dir exp/nac_mappings
echo
for p in sttts_multi:BM2/BM3 sttts:B3; do
  n=${p%%:*}; sys=${p#*:}; m=${n//_/-}; v=venv_$n
  echo "== $sys ($n, own environment $v/)"
  for s in venv cuda pytorch; do mark .done-$s-$m; done
  mark .done-$m-requirements; mark .done-espeak
  dir $v
  if [ -x $v/bin/python ]; then
    imp $v/bin/python torch $v; imp $v/bin/python speechbrain $v
    [ $n = sttts ] && imp $v/bin/python espnet $v
  fi
  dir exp/${n}_models
  # informational only: with NEW_INSTALL_TRIGGER=no (cache_env.sh) a missing hash file changes nothing
  [ -f .install-hash-$n ] || ok info "no .install-hash-$n: harmless, it only prints 'First install of ...'"
  echo
done
echo "Every NO above means: that system's install.sh will try to install it when it runs."
