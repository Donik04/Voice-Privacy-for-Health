#!/bin/bash
# Run on the CLUSTER from anywhere, after the two apply scripts. Checks that every file each
# anonymization system loads is in place (unpacked, non-empty). Read-only: changes nothing.
#     bash health/setup/verify_models.sh
cd "$(dirname "$0")/../.."
miss=0
have() {  # have <path>: a non-empty file, or a non-empty folder
  if [ -s "$1" ] || { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; }; then
    printf "   ok       %8s  %s\n" "$(du -shL "$1" 2>/dev/null | cut -f1)" "$1"
  else
    printf "   MISSING            %s\n" "$1"; miss=$((miss+1))
  fi
}
W=exp/sttts_multi_models/whisper-large-v3/models--openai--whisper-large-v3/snapshots/06f233fe06e710322aca913c1bc4249a0d71fce1
H=.cache/huggingface/hub/models--facebook--hubert-base-ls960/snapshots/dba3bb02fda4248b6e082697eee756de8fe8aa8a
T=.cache/torch/hub

echo "== B2 McAdams: no model files needed"
echo "== BM1 (ssl)"
have exp/ssl_models/hubert_base_ls960.pt
have exp/ssl_models/provided
have exp/ssl_models/spk_embedding/libritts_train_other_500/xvector.scp
have exp/ssl_models/spk2gender
have third_party/fairseq/setup.py
echo "== B3 (sttts)"
have exp/sttts_models/asr/asr_branchformer_tts-phn_en.zip
have exp/sttts_models/tts/Embedding/embedding_function.pt
have exp/sttts_models/tts/Aligner/aligner.pt
have exp/sttts_models/tts/FastSpeech2_Multi/prosody_cloning.pt
have exp/sttts_models/tts/HiFiGAN_combined/best.pt
have exp/sttts_models/anonymization
have $T/snakers4_silero-vad_master/hubconf.py
echo "== B4 (nac)"
for f in text_2 coarse_2 fine_2; do have exp/nac_models/$f.pt; done
have exp/nac_mappings/suno_voices/v2
have $H/pytorch_model.bin
have "$HOME/.local/share/tts/suno/bark_v0/tokenizer.pth"
have $T/checkpoints/encodec_24khz-d7cc33bc.th
have third_party/nac-requirements
echo "== B5 (asrbn)"
have $T/deep-privacy_SA-toolkit_master/hubconf.py
have $T/checkpoints/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt
echo "== BM2 / BM3 (sttts_multi)"
have $W/model.safetensors
have $W/tokenizer.json
have exp/sttts_multi_models/spkrec-ecapa-voxceleb/embedding_model.ckpt
for f in embedding_gan ToucanTTS_Meta Vocoder aligner; do have exp/sttts_multi_models/$f.pt; done
have anonymization/modules/sttts_multi/tts/IMSToucan/Preprocessing/multilinguality/iso_lookup.json
have $T/snakers4_silero-vad_master/hubconf.py
have third_party/espeak-ng-1.52.0.tar.gz
echo "== Evaluation (health/eval): ASV + diagnosis WavLM attacker; Whisper for WER is the BM2 one above"
have exp/asv_ssl/embedding_model.ckpt
have exp/asv_ssl/WavLM-Large.pt

echo
if [ $miss = 0 ]; then echo "ALL MODELS IN PLACE"
else echo "$miss MISSING -> rerun the apply scripts (they list any file that still needs re-uploading)"; exit 1; fi
