#!/bin/bash
# Run on the CLUSTER from the repo root, after uploading the folder made by cluster/offline/build_offline_bundle.sh.
# Puts every GitHub/Box download where the VPC installers and pipelines look for it, and points the
# installers at the local copies instead of GitHub. Safe to rerun.
# Anything already in those places (e.g. half-finished downloads from earlier install attempts)
# is REPLACED with the verified bundle copy, so old leftovers cannot break the run.
#     bash health/cluster/offline/apply_offline_bundle.sh offline
set -e
cd "$(dirname "$0")/../../.."
B=$(cd "${1:-offline}" && pwd)
repo=$PWD
hub=$repo/.cache/torch/hub          # TORCH_HOME/hub, see cache_env.sh

check_bundle() {  # stop unless every file listed in SHA256SUMS arrived intact
  local name; name=$(basename "$B")
  echo "== checking checksums of $B"
  if [ ! -f "$B/SHA256SUMS" ]; then
    echo "STOP: $B/SHA256SUMS is missing, so the upload of $name is incomplete. Upload it again:"
    echo "   scp -r uploads/$name dkucc:STATS-402/Voice-Privacy-Challenge-2026/"; exit 1
  fi
  local bad; bad=$(cd "$B" && sha256sum -c SHA256SUMS 2>/dev/null | grep -v ': OK$' | sed 's/: .*//')
  if [ -n "$bad" ]; then
    echo "STOP: these files are missing or incomplete (the upload was cut off). Nothing was changed."
    echo "Re-send each one from PowerShell, then run this script again:"
    for f in $bad; do
      d=$(dirname "$f"); [ "$d" = . ] && d= || d="$d/"
      echo "   scp uploads/$name/$f dkucc:STATS-402/Voice-Privacy-Challenge-2026/$name/$d"
    done
    exit 1
  fi
  echo "   all $(wc -l < "$B/SHA256SUMS") files intact"
}
check_bundle

untar() {  # untar <archive> <dest>: replace <dest> with the archive contents (top-level folder dropped)
  rm -rf "$2" && mkdir -p "$2" && tar -xzf "$1" --strip-components=1 -C "$2" && echo "   unpacked $2"
}

echo "== source code"
untar "$B/fairseq.tar.gz"          third_party/fairseq            # BM1 (ssl)
untar "$B/nac-requirements.tar.gz" third_party/nac-requirements   # B4 (nac)
mkdir -p third_party && cp -f "$B/espeak-ng-1.52.0.tar.gz" third_party/   # B3, BM2/BM3

echo "== models"
rm -rf exp/ssl_models && mkdir -p exp && unzip -q "$B/ssl_models.zip" -d exp     # BM1
cp "$B/hubert_base_ls960.pt" exp/ssl_models/ && echo "   exp/ssl_models"
rm -rf exp/nac_mappings && unzip -q "$B/nac_speaker_mappings.zip" -d exp/nac_mappings && echo "   exp/nac_mappings"  # B4
mkdir -p exp/sttts_multi_models                                 # BM2/BM3
for f in embedding_gan.pt ToucanTTS_Meta.pt Vocoder.pt aligner.pt; do
  cp -f "$B/$f" exp/sttts_multi_models/ && echo "   exp/sttts_multi_models/$f"
done
rm -rf exp/sttts_models && mkdir -p exp/sttts_models                       # B3
for z in asr tts anonymization; do unzip -oq "$B/sttts_$z.zip" -d exp/sttts_models; done
echo "   exp/sttts_models"

echo "== torch.hub cache ($hub)"                                 # B5 code + weights, silero VAD (B3/BM2/BM3)
untar "$B/SA-toolkit.tar.gz" "$hub/deep-privacy_SA-toolkit_master"
untar "$B/silero-vad.tar.gz" "$hub/snakers4_silero-vad_master"
ck=$hub/checkpoints/hifigan_bn_tdnnf_wav2vec2_vq_48_v1
mkdir -p "$ck" && cp -f "$B/asrbn_final.pt" "$ck/final.pt" && echo "   $ck/final.pt"

echo "== pointing installers at the local copies"
patch() {  # patch <file> <sed expression> <description>
  if grep -q "github.com" "$1" && sed -i "$2" "$1"; then echo "   $3"; fi
}
patch anonymization/pipelines/ssl/requirements.txt \
  "s#^git+https://github.com/One-sixth/fairseq.git#fairseq @ file://$repo/third_party/fairseq#" "ssl: fairseq from third_party/"
# (a bare path breaks utils/dependencies.py, which needs a package name: hence "fairseq @ file://...")
patch anonymization/pipelines/nac/install.sh \
  's#git clone https://github.com/m-pana/nac-requirements.git \$coqui_tts_dir#cp -r third_party/nac-requirements $coqui_tts_dir#' \
  "nac: coqui_tts from third_party/"
for p in sttts sttts_multi; do
  patch anonymization/pipelines/$p/install.sh \
    's#wget https://github.com/espeak-ng/espeak-ng/archive/\$ESPAK_VERSION/espeak-ng-\$ESPAK_VERSION.tar.gz#cp third_party/espeak-ng-$ESPAK_VERSION.tar.gz .#' \
    "$p: espeak-ng from third_party/"
done
# B3's installer calls `conda`, which only exists as an interactive alias of micromamba (env.sh), so it
# fails inside a script. BM2/BM3 simply pip-install; do the same for sentencepiece.
if grep -q "^ *conda install -c conda-forge sentencepiece" anonymization/pipelines/sttts/install.sh; then
  sed -i 's#^\( *\)conda install -c conda-forge sentencepiece==0.2.1#\1pip3 install sentencepiece==0.2.1#' \
    anonymization/pipelines/sttts/install.sh && echo "   sttts: sentencepiece via pip (no conda)"
fi
# espnet==202310 pins sentencepiece==0.1.97, which has no Python 3.11 wheel and is built from source. Its
# CMakeLists asks for CMake < 3.5, which CMake 4 (what micromamba installs) refuses unless told otherwise.
if ! grep -q CMAKE_POLICY_VERSION_MINIMUM anonymization/pipelines/sttts/install.sh; then
  sed -i 's#^\( *\)pip3 install -r anonymization/pipelines/sttts/requirements.txt#\1export CMAKE_POLICY_VERSION_MINIMUM=3.5\n&#' \
    anonymization/pipelines/sttts/install.sh && echo "   sttts: CMake 4 can build sentencepiece 0.1.97"
fi

echo
echo "github.com lines left in the installers. These only run when their file/folder is missing,"
echo "and the bundle has just put all of them in place, so they are skipped:"
grep -n "github.com" anonymization/pipelines/*/install.sh anonymization/pipelines/ssl/requirements.txt \
  | grep -v "^\s*#" | grep -E "wget|curl|git clone|git\+" || echo "   none"
echo "Done. Next: bash health/setup/install_all_anonymizers.sh   (no proxy needed)"
