#!/usr/bin/env python3
"""Build the manifest CSV for TORGO (English dysarthria: cerebral palsy / ALS vs. controls).

Layout (the archives unpack flat; the TORGO page documents an extra {F,FC,M,MC}/ level, also accepted):
    <root>/<SPK>/Session<k>/{wav_headMic,wav_arrayMic}/<NNNN>.wav
    <root>/<SPK>/Session<k>/prompts/<NNNN>.txt
Speaker codes: F01, M03 = dysarthric; FC01, MC02 = control ('C' after the gender letter).
Audio is already 16 kHz mono.

Choices made here:
  * one microphone per utterance (head-worn preferred, array mic where the head mic file is
    missing or unreadable -- a few TORGO wavs have broken headers) so no utterance is counted twice;
  * prompts 'xxx' (noise / unusable) are dropped;
  * task: 'description' (prompt names a *.jpg picture card), 'word' (one token),
    'sentence' (several tokens). This raw token count is kept unchanged because it defines the existing
    data dirs; it wrongly puts 206 bracketed instructions and 85 annotated single words into 'sentence'.
  * item_kind / prompt_key: the corrected classification and the normalized prompt (see item_kind()).
    prepare_corpus.py copies both into labels.csv; health/data/annotate_labels.py adds them to existing dirs.

Usage:
    python health/data/manifests/make_manifest_torgo.py /path/to/TORGO health/data/manifests/torgo.csv
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

SPK = re.compile(r"^([FM])(C?)(\d+)$")


def readable(wav: Path) -> bool:
    """Header check only (cheap): soundfile can open it and it has samples."""
    try:
        return sf.info(str(wav)).frames > 0
    except Exception:
        return False


def task_of(prompt: str) -> str:
    """Legacy grouping that DEFINES the existing data dirs (torgo_sentence = more than one raw token).
    Do not change it: prepare_corpus.py numbers utterances in manifest order within the selected task, so a
    different grouping would renumber torgo_sentence and orphan every anonymized output. The corrected
    classification is the separate `item_kind` column (and health/data/annotate_labels.py for existing dirs)."""
    if ".jpg" in prompt.lower():
        return "description"
    return "word" if len(prompt.split()) <= 1 else "sentence"


def prompt_key(prompt: str) -> str:
    """Prompt without terminal escape codes, bracketed notes, case and punctuation (same as annotate_labels.py)."""
    p = re.sub(r"\x1b?\[[0-9;]*[A-D]", "", prompt)
    p = re.sub(r"\[[^\]]*\]", "", p)
    return " ".join(re.sub(r"[^a-z' ]", " ", p.lower()).split())


def item_kind(prompt: str) -> str:
    """What the item really is: 'description' (picture card), 'instruction' (a bracketed task such as
    '[say Ah-P-Eee repeatedly]' or '[relax your mouth ...]': non-speech, DDK, sustained vowels), 'word'
    (one token after removing notes, e.g. 'tear [as in "tear in my eye"]'), or 'sentence'."""
    if ".jpg" in prompt.lower():
        return "description"
    if re.match(r"^\s*\[", prompt):
        return "instruction"
    return "word" if len(prompt_key(prompt).split()) <= 1 else "sentence"


def main(root, out_csv):
    root = Path(root)
    rows, n_xxx, n_noprompt, n_fallback, bad = [], 0, 0, 0, []
    # The archives unpack flat (<root>/F01/...) even though the TORGO page documents <root>/F/F01/...;
    # accept both layouts.
    spk_dirs = {p.resolve() for pat in ("*", "*/*") for p in root.glob(pat)
                if p.is_dir() and SPK.match(p.name)}
    for spk_dir in sorted(spk_dirs, key=lambda p: p.name):
        g, ctrl, _ = SPK.match(spk_dir.name).groups()
        for sess in sorted(spk_dir.glob("Session*")):
            cands = {}  # stem -> [headMic file, arrayMic file], in order of preference
            for mic in ("wav_headMic", "wav_arrayMic"):
                for w in (sess / mic).glob("*.wav"):
                    cands.setdefault(w.stem, []).append(w)
            for stem, files in sorted(cands.items()):
                # a few TORGO files have broken headers: fall back to the other mic, else drop
                wav = next((f for f in files if readable(f)), None)
                if wav is None:
                    bad.extend(files)
                    continue
                if wav is not files[0]:
                    n_fallback += 1
                ptxt = sess / "prompts" / f"{stem}.txt"
                if not ptxt.exists():
                    n_noprompt += 1
                    continue
                prompt = " ".join(ptxt.read_text(encoding="utf-8", errors="replace").split())
                if not prompt or prompt.lower().startswith("xxx"):
                    n_xxx += 1
                    continue
                task = task_of(prompt)
                rows.append({"path": str(wav.resolve()), "speaker": spk_dir.name,
                             "label": 0 if ctrl else 1, "gender": g.lower(), "lang": "en",
                             "task": task, "prompt": "" if task == "description" else prompt,
                             "mic": wav.parent.name, "session": sess.name,
                             "item_kind": item_kind(prompt),
                             "prompt_key": "" if task == "description" else prompt_key(prompt)})
    if not rows:
        sys.exit(f"no TORGO wav files found under {root} "
                 f"(expected {root}/F01/Session1/wav_headMic/... or {root}/F/F01/Session1/...)")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    spk = {r["speaker"]: r["label"] for r in rows}
    print(f"{len(rows)} utterances, {len(spk)} speakers "
          f"({sum(spk.values())} dysarthric / {len(spk) - sum(spk.values())} control)")
    print("per task:", dict(Counter(r["task"] for r in rows)))
    print("item kinds within task 'sentence':",
          dict(Counter(r["item_kind"] for r in rows if r["task"] == "sentence")),
          "(only item_kind 'sentence' belongs in the analysis: run health/data/annotate_labels.py)")
    print("per mic :", dict(Counter(r["mic"] for r in rows)))
    print(f"dropped: {n_xxx} 'xxx' prompts, {n_noprompt} wavs without a prompt file, "
          f"{len({f.parent.parent / f.stem for f in bad})} utterances with no readable wav")
    print(f"used the array mic for {n_fallback} utterances whose head-mic file is unreadable")
    if bad:
        bad_list = Path(out_csv).with_suffix(".unreadable.txt")
        bad_list.write_text("".join(f"{f}\n" for f in bad), encoding="utf-8")
        print(f"unreadable files listed in {bad_list}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
