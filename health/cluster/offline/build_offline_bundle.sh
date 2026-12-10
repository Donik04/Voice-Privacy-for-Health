#!/bin/bash
# Run on the LAPTOP (Git Bash). Downloads everything the VPC 2026 anonymizers fetch from GitHub/Box
# (which DKUCC cannot reach) into one folder, ready to upload. Resumable: rerun to continue.
# Hugging Face models are NOT included: the cluster gets them from hf-mirror.com directly.
#     bash health/cluster/offline/build_offline_bundle.sh                 # -> uploads/offline/
set -e
here="$(cd "$(dirname "$0")/../../.." && pwd)"
out="${1:-$here/uploads/offline}"
mkdir -p "$out"
cd "$out"

# name | expected bytes (empty = unknown) | url
assets=(
  "ssl_models.zip|2148232095|https://duke.app.box.com/shared/static/qe1idwbhzaueyoziimjm6wo56olhtnf7"
  "hubert_base_ls960.pt|1136468879|https://dl.fbaipublicfiles.com/hubert/hubert_base_ls960.pt"
  "fairseq.tar.gz||https://codeload.github.com/One-sixth/fairseq/tar.gz/44800430a728c2216fd1cf1e8daa672f50dfacba"
  "nac-requirements.tar.gz||https://codeload.github.com/m-pana/nac-requirements/tar.gz/f94dd912e33fc45326e815c7677ca7825a4b1430"
  "nac_speaker_mappings.zip|2585085|https://github.com/m-pana/nac-requirements/releases/download/1.0/nac_speaker_mappings.zip"
  "espeak-ng-1.52.0.tar.gz||https://github.com/espeak-ng/espeak-ng/archive/1.52.0/espeak-ng-1.52.0.tar.gz"
  "embedding_gan.pt|1261865|https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.0/embedding_gan.pt"
  "ToucanTTS_Meta.pt|200797803|https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.1/ToucanTTS_Meta.pt"
  "Vocoder.pt|124772377|https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.1.1/Vocoder.pt"
  "aligner.pt|170269575|https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.1/aligner.pt"
  "sttts_asr.zip||https://github.com/DigitalPhonetics/speaker-anonymization/releases/download/v2.0/asr.zip"
  "sttts_tts.zip||https://github.com/DigitalPhonetics/speaker-anonymization/releases/download/v2.0/tts.zip"
  "sttts_anonymization.zip||https://github.com/DigitalPhonetics/speaker-anonymization/releases/download/v2.0/anonymization.zip"
  "SA-toolkit.tar.gz||https://codeload.github.com/deep-privacy/SA-toolkit/tar.gz/22c298edfa3ef92accf347053cd00826702a2c0d"
  "asrbn_final.pt|1369146117|https://github.com/deep-privacy/SA-toolkit/releases/download/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt"
  "silero-vad.tar.gz||https://codeload.github.com/snakers4/silero-vad/tar.gz/066409f3d9db45a30d21dfcbf9147826ffdd7052"
)

# reuse files already downloaded into uploads/
for f in ssl_models.zip hubert_base_ls960.pt; do
  [ -f "$here/uploads/$f" ] && [ ! -f "$f" ] && mv "$here/uploads/$f" . && echo "reused uploads/$f"
done

fail=0
for a in "${assets[@]}"; do
  IFS='|' read -r name size url <<< "$a"
  have=$( [ -f "$name" ] && stat -c %s "$name" || echo 0 )
  if [ -n "$size" ] && [ "$have" = "$size" ]; then echo "ok    $name"; continue; fi
  if [ -z "$size" ] && [ -f "$name.done" ]; then echo "ok    $name"; continue; fi
  echo "get   $name"
  if [ -n "$size" ]; then
    curl -fL --retry 5 --retry-delay 5 -C - -o "$name" "$url" || { echo "FAIL  $name"; fail=1; continue; }
    got=$(stat -c %s "$name")
    [ "$got" = "$size" ] || { echo "FAIL  $name: $got bytes, expected $size"; fail=1; continue; }
  else  # unknown size (archives generated on the fly): download fresh, then test the archive
    curl -fL --retry 5 --retry-delay 5 -o "$name.part" "$url" || { echo "FAIL  $name"; fail=1; continue; }
    case "$name" in
      *.zip)    python -c "import zipfile,sys; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)" "$name.part" ;;
      *.tar.gz) tar -tzf "$name.part" > /dev/null ;;
    esac || { echo "FAIL  $name: corrupt archive"; fail=1; continue; }
    mv "$name.part" "$name"; touch "$name.done"
  fi
  echo "ok    $name"
done

[ $fail = 0 ] || { echo; echo "Some downloads failed; rerun this script to resume."; exit 1; }
sha256sum $(for a in "${assets[@]}"; do echo "${a%%|*}"; done) > SHA256SUMS
echo
du -ch $(for a in "${assets[@]}"; do echo "${a%%|*}"; done) | tail -1
echo "Bundle complete: $out"
echo "Upload:  scp -r \"$out\" dkucc:STATS-402/Voice-Privacy-Challenge-2026/"
