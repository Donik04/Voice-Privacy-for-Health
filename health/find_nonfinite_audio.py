#!/usr/bin/env python3
"""Find the recordings that make B3 (sttts) crash with "Audio buffer is not finite everywhere".

Repeats B3's prosody-extraction preprocessing on every file of a data dir (pyloudnorm to -30 LUFS, then
peak normalisation, as in anonymization/modules/sttts/tts/IMSToucan/Preprocessing/AudioPreprocessor.py)
and lists each file where a step gives inf/NaN, with the step. Read-only. Use B3's venv (pyloudnorm):

    venv_sttts/bin/python health/find_nonfinite_audio.py data/torgo_sentence
"""
import sys
import warnings

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

warnings.filterwarnings("ignore")


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/torgo_sentence"
    bad, n = [], 0
    meters = {}
    for ln in open(f"{d}/wav.scp", encoding="utf-8"):
        parts = ln.split(maxsplit=1)
        if len(parts) != 2:
            continue
        utt, path = parts[0], parts[1].strip()
        n += 1
        try:
            x, sr = sf.read(path)
        except Exception as e:  # noqa: BLE001
            bad.append((utt, "unreadable", str(e)[:60]))
            continue
        if x.ndim == 2:
            x = x.mean(1)
        if not np.isfinite(x).all():
            bad.append((utt, "raw file has NaN/inf", ""))
            continue
        meter = meters.setdefault(sr, pyln.Meter(sr))
        try:
            loud = meter.integrated_loudness(x)
        except ValueError as e:
            bad.append((utt, "too short for loudness meter", f"{len(x) / sr:.2f}s"))
            continue
        info = f"{len(x) / sr:.2f}s peak={np.abs(x).max():.5f} loudness={loud:.1f} LUFS"
        if not np.isfinite(loud):
            bad.append((utt, "loudness -inf (silent/gated)", info))
            continue
        y = pyln.normalize.loudness(x, loud, -30.0)
        peak = np.abs(y).max()
        if not np.isfinite(peak) or peak == 0:
            bad.append((utt, "peak 0 or inf after loudness norm", info))
            continue
        if not np.isfinite(y / peak).all():
            bad.append((utt, "NaN after peak norm", info))
    print(f"{d}: {n} files, {len(bad)} would give a non-finite wave in B3")
    for b in bad:
        print("  ", *b)


if __name__ == "__main__":
    main()
