#!/bin/bash
# Remove leftovers of interrupted/failed model downloads so the installers fetch them again.
# The VPC installers skip a download when its file/folder already exists, even if it is empty.
# Safe to run any time; it never touches complete downloads or the Python environments.
#     bash health/setup/cleanup_partial.sh
cd "$(dirname "$0")/../.."

f=anonymization/modules/sttts_multi/tts/IMSToucan/Preprocessing/multilinguality/iso_lookup.json
[ -e "$f" ] && [ ! -s "$f" ] && rm -f "$f" && echo "removed empty $f"

find exp -name "*.pt" -size 0 -print -delete 2>/dev/null | sed 's/^/removed empty /'
find exp anonymization -maxdepth 4 -name "*.zip" -size 0 -print -delete 2>/dev/null | sed 's/^/removed empty /'

for d in exp/ssl_models exp/nac_mappings exp/sttts_models exp/sttts_multi_models; do
  if [ -d "$d" ] && [ -z "$(ls -A "$d")" ]; then rm -rf "$d"; echo "removed empty $d"; fi
done
if [ -d exp/ssl_models ] && [ ! -s exp/ssl_models/hubert_base_ls960.pt ]; then
  rm -rf exp/ssl_models; echo "removed incomplete exp/ssl_models (no hubert_base_ls960.pt)"
fi
if [ -d exp/sttts_models ] && { [ ! -d exp/sttts_models/asr ] || [ ! -d exp/sttts_models/tts ]; }; then
  rm -rf exp/sttts_models; echo "removed incomplete exp/sttts_models (needs asr/ and tts/)"
fi
echo "cleanup done"
