#!/usr/bin/env python3
"""Turn a corpus manifest (CSV) into 16 kHz mono WAVs plus a VPC/Kaldi-style data dir.

Manifest columns (header required):
    path      absolute or relative path to the original audio file
    speaker   speaker id, unique within the corpus
    label     diagnosis label (e.g. 1 = patient, 0 = healthy control)
    gender    m / f   (several anonymizers pick pseudo-speakers by gender)
    lang      ISO 639-1 code: it / es / de / en ...
    task      optional (vowel, ddk, reading, interview, ...)
    prompt    optional reference text (copied to labels.csv; useful for WER / transcript attacks)
    ...       any other columns (diagnosis, age, ...) are copied to labels.csv as well

Writes:
    <wav_out>/<speaker>/<utt>.wav                 16 kHz, mono, 16-bit
    data/<name>/{wav.scp,utt2spk,spk2utt,spk2gender,utt2lang}
    data/<name>/labels.csv                        utt, speaker, label, task, lang, duration, source path

Run from the VPC repo root, e.g.
    python health/data/prepare_corpus.py --manifest health/data/manifests/androids.csv \
        --name androids_reading --task reading --wav_out /path/to/scratch/wav16k/androids
"""
import argparse
import csv
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
STD_COLS = {"path", "speaker", "label", "gender", "lang", "task", "prompt"}


def clean(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", s)


def read_nsp(path: Path):
    """Kay/CSL .nsp (Saarbruecken Voice Database): FORM/DS16 container, HEDR or HDR8 chunk with the
    sample rate at byte 20, SDA_ chunk with 16-bit mono PCM."""
    b = path.read_bytes()
    if b[:4] != b"FORM" or b[4:8] != b"DS16":
        raise ValueError("not an NSP file")
    pos, sr, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], int.from_bytes(b[pos + 4:pos + 8], "little")
        body = b[pos + 8:pos + 8 + size]
        if cid in (b"HEDR", b"HDR8"):
            sr = int.from_bytes(body[20:24], "little")
        elif cid == b"SDA_":
            data = np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2")
        pos += 8 + size + (size & 1)
    if sr is None or data is None:
        raise ValueError("NSP file without HEDR/SDA_ chunk")
    return (data.astype("float32") / 32768.0)[:, None], sr


def load_16k_mono(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".nsp":
        x, sr = read_nsp(path)
    else:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype("float32")
    peak = np.abs(x).max() if x.size else 0.0
    if peak > 1.0:  # avoid clipping after resampling
        x = x / peak * 0.99
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True, help="dataset name -> data/<name>; letters, digits, underscore")
    ap.add_argument("--wav_out", required=True, help="where the 16 kHz copies go (use scratch/project space)")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--task", default=None, help="keep only rows with this task")
    ap.add_argument("--min_dur", type=float, default=0.3, help="skip files shorter than this (s)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (for smoke tests)")
    ap.add_argument("--overwrite", action="store_true", help="rebuild an existing data dir (ids must stay the same)")
    ap.add_argument("--allow_renumber", action="store_true",
                    help="with --overwrite: allow ids to change (all anonymized outputs become invalid)")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_]+", args.name):
        sys.exit("--name may only contain letters, digits and underscores")

    rows = list(csv.DictReader(open(args.manifest, newline="", encoding="utf-8")))
    need = {"path", "speaker", "label", "gender", "lang"}
    missing = need - set(rows[0].keys() if rows else [])
    if missing:
        sys.exit(f"manifest is missing columns: {sorted(missing)}")
    if args.task:
        rows = [r for r in rows if r.get("task", "") == args.task]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        sys.exit("no rows left after filtering")

    corpus = clean(args.name)
    data_dir = Path(args.data_root) / args.name
    wav_out = Path(args.wav_out).resolve()
    # Anonymized outputs (data/<name>_<system>/) are keyed by this dir's utterance ids, and the ids are
    # counters in manifest order: rebuilding from a changed manifest renumbers them and silently pairs every
    # anonymized file with the wrong original. Add columns with health/data/annotate_labels.py instead.
    old_map = {}
    if (data_dir / "labels.csv").exists():
        if not args.overwrite:
            sys.exit(f"{data_dir} already exists. Rebuilding it can renumber utterances and orphan the anonymized "
                     f"outputs; to add analysis columns use health/data/annotate_labels.py. Pass --overwrite to "
                     f"rebuild anyway (stops if any utterance id would map to a different source file).")
        old_map = {r["utt"]: r.get("source", "") for r in
                   csv.DictReader(open(data_dir / "labels.csv", newline="", encoding="utf-8"))}
    data_dir.mkdir(parents=True, exist_ok=True)

    wav_scp, utt2spk, spk2gender, utt2lang, labels = {}, {}, {}, {}, []
    per_spk_count = {}
    skipped = 0
    for r in rows:
        src = Path(r["path"]).expanduser()
        spk = f"{corpus}-{clean(r['speaker'])}"
        g = r["gender"].strip().lower()[:1]
        if g not in ("m", "f"):
            sys.exit(f"gender must be m/f, got {r['gender']!r} for {src}")
        if spk in spk2gender and spk2gender[spk] != g:
            sys.exit(f"speaker {spk} has inconsistent gender in the manifest")
        try:
            x = load_16k_mono(src)
        except Exception as e:  # unreadable file: report and continue
            print(f"[skip] {src}: {e}", file=sys.stderr)
            skipped += 1
            continue
        dur = len(x) / TARGET_SR
        if dur < args.min_dur:
            skipped += 1
            continue
        n = per_spk_count.get(spk, 0)
        per_spk_count[spk] = n + 1
        utt = f"{spk}-{n:05d}"  # speaker-prefixed ids keep Kaldi sort order consistent
        out = wav_out / spk / f"{utt}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), x, TARGET_SR, subtype="PCM_16")

        wav_scp[utt] = str(out)
        utt2spk[utt] = spk
        spk2gender[spk] = g
        utt2lang[utt] = r["lang"].strip().lower()
        labels.append({"utt": utt, "speaker": spk, "label": r["label"], "task": r.get("task", ""),
                       "lang": utt2lang[utt], "duration": f"{dur:.3f}", "source": str(src),
                       "prompt": r.get("prompt", ""),
                       **{k: v for k, v in r.items() if k not in STD_COLS}})

    if old_map and not args.allow_renumber:
        new_map = {d["utt"]: d["source"] for d in labels}
        changed = [u for u in new_map if u in old_map and old_map[u] != new_map[u]]
        gone = sorted(set(old_map) - set(new_map))
        if changed or gone:
            sys.exit(f"{data_dir}: NOT written. {len(changed)} utterance ids would point at a different source "
                     f"file and {len(gone)} would disappear (e.g. {(changed or gone)[0]}); every anonymized "
                     f"output of this dataset would be mismatched. Fix the manifest, or rebuild under a new "
                     f"--name, or pass --allow_renumber and re-run all anonymizers. (The 16 kHz copies in "
                     f"{wav_out} may already be rewritten; rerun without changes to restore them.)")

    def write(fname, mapping):
        with open(data_dir / fname, "w", encoding="utf-8") as f:
            for k in sorted(mapping):
                f.write(f"{k} {mapping[k]}\n")

    spk2utt = {}
    for u, s in sorted(utt2spk.items()):
        spk2utt.setdefault(s, []).append(u)
    write("wav.scp", wav_scp)
    write("utt2spk", utt2spk)
    write("spk2utt", {s: " ".join(us) for s, us in spk2utt.items()})
    write("spk2gender", spk2gender)
    write("utt2lang", utt2lang)
    with open(data_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0].keys()))
        w.writeheader()
        w.writerows(sorted(labels, key=lambda d: d["utt"]))

    hours = sum(float(d["duration"]) for d in labels) / 3600
    n_pos = len({d["speaker"] for d in labels if str(d["label"]) == "1"})
    print(f"{data_dir}: {len(labels)} utts, {len(spk2gender)} speakers "
          f"({n_pos} with label 1), {hours:.2f} h, skipped {skipped}")


if __name__ == "__main__":
    main()
