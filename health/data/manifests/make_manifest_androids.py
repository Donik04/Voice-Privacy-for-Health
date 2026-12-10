#!/usr/bin/env python3
"""Build the manifest CSV for the Androids depression corpus.

File names follow  nn_XGmm_t.wav  (README of github.com/androidscorpus/data):
    nn  speaker number (unique only within a group)   X  P = depressed, C = control
    G   M / F                                         mm age, t education level
A speaker is uniquely identified by nn_X.

Reading task : Reading-Task/{HC,PT}/*.wav            -> task "reading"
Interview    : Interview-Task/audio_clip/<spk>/*.wav -> task "interview" (pre-segmented clips)

Usage:
    python health/data/manifests/make_manifest_androids.py /path/to/Androids-Corpus health/data/manifests/androids.csv
"""
import csv
import re
import sys
from pathlib import Path

PAT = re.compile(r"(\d+)_([PCX])([MF])(\d+)_(\d|x)", re.IGNORECASE)  # education 'x' = unknown (59_P, 60_P)


def parse(*names):
    for n in names:
        m = PAT.search(n)
        if m:
            return m
    return None


def main(root, out_csv):
    root = Path(root)
    rows, bad = [], []
    sources = [("reading", sorted((root / "Reading-Task").rglob("*.wav"))),
               ("interview", sorted((root / "Interview-Task" / "audio_clip").rglob("*.wav")))]
    for task, files in sources:
        for f in files:
            m = parse(f.name, f.parent.name)
            if not m:
                bad.append(f)
                continue
            nn, cond, g, _age, _edu = m.groups()
            cond = cond.upper()
            if cond == "X":  # condition not given: infer from the HC/PT folder
                cond = "P" if "PT" in f.parts else "C"
            rows.append({"path": str(f.resolve()), "speaker": f"{int(nn):02d}{cond}",
                         "label": 1 if cond == "P" else 0, "gender": g.lower(),
                         "lang": "it", "task": task})
    if not rows:
        sys.exit(f"no wav files found under {root}; point this at the unzipped corpus folder")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for task in ("reading", "interview"):
        spk = {r["speaker"] for r in rows if r["task"] == task}
        pt = {s for s in spk if s.endswith("P")}
        print(f"{task}: {sum(r['task'] == task for r in rows)} files, {len(spk)} speakers "
              f"({len(pt)} depressed / {len(spk) - len(pt)} HC)")
    if bad:
        print(f"WARNING: {len(bad)} files did not match nn_XGmm_t, e.g. {bad[0]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
