#!/usr/bin/env python3
"""Make finished B4 (NAC) and BM1 (SSL) outputs visible to the evaluators, without rerunning them.

Both pipelines write only data/<ds>_<system>/wav/*.wav: no wav.scp / utt2spk, so health/eval found
"no output dir for systems ['B4', 'BM1']". This copies data/<ds>/'s files next to the wavs and writes a
wav.scp that points at them (the fixed pipelines now do the same at the end of a run). Never touches the
wavs; safe to rerun. From the VPC repo root on the cluster:

    python health/index_outputs.py                          # every data/*_B4/ and data/*_BM1/
    python health/index_outputs.py --systems B4 saarb_vowel # one system, one dataset

An output is looked up as wav/<utt id>.wav (BM1) or wav/<input file stem>.wav (B4); with the 16 kHz copies
from prepare_corpus.py both are the same name. Utterances without an output are left out and counted:
"INCOMPLETE" means the run stopped early or failed on those files.
"""
import argparse
import glob
import os
import shutil


def index(ds, system):
    src, out = os.path.join("data", ds), os.path.join("data", f"{ds}_{system}")
    wav_dir = os.path.join(out, "wav")
    if not os.path.isfile(os.path.join(src, "wav.scp")):
        return print(f"{ds}_{system}: data/{ds}/wav.scp not found, skipped")
    if not os.path.isdir(wav_dir):
        return print(f"{ds}_{system}: {wav_dir}/ not found (nothing was written), skipped")
    for p in glob.glob(os.path.join(src, "*")):
        if os.path.isfile(p) and os.path.basename(p) != "wav.scp":
            shutil.copy(p, out)
    lines, missing = [], []
    with open(os.path.join(src, "wav.scp"), encoding="utf-8") as f:
        for ln in f:
            parts = ln.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            utt, path = parts
            stem = os.path.splitext(os.path.basename(path.split()[-1]))[0]
            for name in dict.fromkeys((utt, stem)):
                wav = os.path.join(wav_dir, name + ".wav")
                if os.path.isfile(wav) and os.path.getsize(wav) > 44:
                    lines.append(f"{utt} {wav}\n")
                    break
            else:
                missing.append(utt)
    with open(os.path.join(out, "wav.scp"), "w", encoding="utf-8") as f:
        f.writelines(sorted(lines))
    n = len(lines) + len(missing)
    flag = f"   INCOMPLETE: {len(missing)} missing, e.g. {missing[:3]}" if missing else ""
    print(f"{ds}_{system}: {len(lines)}/{n} utterances -> {out}/wav.scp{flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="original dataset names (default: every one with outputs)")
    ap.add_argument("--systems", nargs="+", default=["B4", "BM1"])
    args = ap.parse_args()
    for system in args.systems:
        names = args.datasets or sorted(os.path.basename(d)[:-len(system) - 1]
                                        for d in glob.glob(f"data/*_{system}") if os.path.isdir(d))
        if not names:
            print(f"no data/*_{system}/ folders found")
        for ds in names:
            index(ds, system)


if __name__ == "__main__":
    main()
