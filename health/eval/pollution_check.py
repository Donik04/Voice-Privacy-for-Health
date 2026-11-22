#!/usr/bin/env python3
"""Read-only contamination check of the evaluation inputs (changes nothing, needs no GPU).

For each dataset and each anonymized system it looks for ways original (or stale) audio can have
slipped into the numbers:
    labels      duplicate source files / utterance ids, speakers carrying both labels
    wav.scp     entries that are the ORIGINAL audio paths
    audio       a sample of anonymized files decoded and compared with the original: identical samples,
                or a waveform correlation > 0.99 (= not really anonymized)
    caches      exp/health_eval/features/<system>/{trivial,egemaps}.csv and wavlm_*.npz:
                - rows identical to the original's rows (features computed from the original audio)
                - trivial duration_s that disagrees with the file on disk (cache older than the audio)
                - cache file older than the newest audio file of that system (weak: caches are appended to,
                  so a fresh mtime can still hold old rows)
                - rows whose recorded audio fingerprint (size:mtime, <cache>.fingerprints) differs from the
                  file on disk, also for the Praat cache (markers/_cache) and the Whisper transcripts: these
                  rows were computed from other audio (the evaluators now recompute them)
    transcripts share of Whisper transcripts identical to the original's (info only; high is expected
                for the text-to-speech systems BM2/BM3/B3)

From the VPC repo root on the cluster (login node is fine):
    python health/eval/pollution_check.py saarb_phrase torgo_sentence > ~/pollution_$(date +%Y%m%d).txt 2>&1
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EXP, ORIG, discover_systems, enter_repo, load_labels, original, read_kaldi,  # noqa: E402
                    stale_cached)

FEAT = EXP / "features"


def header_dur(p):
    import soundfile as sf
    try:
        i = sf.info(str(p))
        return i.frames / i.samplerate
    except Exception:  # noqa: BLE001
        return np.nan


def mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return np.nan


def fmt_t(t):
    import time
    return time.strftime("%m-%d %H:%M", time.localtime(t)) if np.isfinite(t) else "-"


def identical_rows(a, b, cols=None):
    """Number of shared utterances whose feature rows are exactly equal (all finite columns)."""
    common = a.index.intersection(b.index)
    if not len(common):
        return 0, 0
    A = a.loc[common, cols] if cols else a.loc[common]
    A = A[[c for c in A.columns if c in b.columns]]  # caches written by different versions
    if A.shape[1] == 0:
        return 0, 0
    B = b.loc[common, A.columns]
    A, B = A.to_numpy(float), B.to_numpy(float)
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    return int((np.all(A == B, axis=1) & ok).sum()), int(ok.sum())


def load_csv(p):
    return pd.read_csv(p, index_col="utt") if p.exists() else None


def load_npz_layer(p, layer=12):
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    X = z["X"]
    return pd.DataFrame(X[:, min(layer, X.shape[1] - 1), :].astype("float32"), index=pd.Index(z["utts"], name="utt"))


def check_dataset(ds, args):
    print(f"\n==================== {ds} ====================")
    labels = load_labels(ds)
    lab = pd.DataFrame(labels.values())
    print(f"labels.csv: {len(lab)} utts, {lab.speaker.nunique()} speakers, "
          f"label counts {lab.label.value_counts().to_dict()}")
    if "source" in lab:
        d = lab[lab.duplicated("source", keep=False)]
        print(f"  duplicate source files: {d.source.nunique()}" + (f"  e.g. {d.source.iloc[0]}" if len(d) else ""))
    mixed = lab.groupby("speaker").label.nunique()
    print(f"  speakers with both labels: {(mixed > 1).sum()}")
    if "age" in lab:
        a = pd.to_numeric(lab.age, errors="coerce")
        print(f"  age: label0 median {a[lab.label == 0].median()}, label1 median {a[lab.label == 1].median()}, "
              f"under 18: {(a < 18).sum()}")

    orig = original(ds)
    o_paths = {str(p) for p in orig.wav.values()}
    systems = discover_systems(ds)
    o_triv = load_csv(FEAT / orig.tag / "trivial.csv")
    o_ege = load_csv(FEAT / orig.tag / "egemaps.csv")
    o_wlm = load_npz_layer(next(iter(sorted((FEAT / orig.tag).glob("wavlm_*.npz"))), Path("/nonexistent")))
    hyp = EXP / "wer" / "_hyp" / args.asr_tag
    o_txt = read_kaldi(hyp / orig.tag / "text") if (hyp / orig.tag / "text").exists() else {}
    rng = np.random.default_rng(0)

    rows = []
    for name, d in systems.items():
        r = {"system": name, "n_scp": len(d.wav)}
        utts = sorted(set(d.wav) & set(orig.wav))
        print(f"[{ds}] {name}: {len(utts)} utts", flush=True)
        # path comparison only (no per-file realpath: each one is several slow NFS calls)
        r["to_orig_audio"] = sum(1 for u in utts if str(d.wav[u]) in o_paths)
        # header durations and audio mtimes for a sample of files (all files is too slow on NFS)
        dur_utts = list(rng.choice(utts, size=min(args.n_headers, len(utts)), replace=False)) if utts else []
        durs = {u: header_dur(d.wav[u]) for u in dur_utts}
        mts = [mtime(d.wav[u]) for u in dur_utts]
        r["missing_files"] = int(sum(1 for v in durs.values() if not np.isfinite(v)))
        r["audio_newest"] = np.nanmax(mts) if mts else np.nan
        # sample of decoded audio vs original
        from common import load_audio
        same = near = n_cmp = 0
        for u in rng.choice(utts, size=min(args.n_audio, len(utts)), replace=False):
            try:
                xa, _ = load_audio(d.wav[u]); xo, _ = load_audio(orig.wav[u])
            except Exception:  # noqa: BLE001
                continue
            n_cmp += 1
            n = min(len(xa), len(xo))
            if n < 400:
                continue
            if len(xa) == len(xo) and np.array_equal(xa, xo):
                same += 1
            elif np.std(xa[:n]) > 0 and np.std(xo[:n]) > 0 and np.corrcoef(xa[:n], xo[:n])[0, 1] > 0.99:
                near += 1
        r["audio_identical"], r["audio_corr>0.99"], r["audio_checked"] = same, near, n_cmp

        # feature caches
        f_dir = FEAT / d.tag
        triv = load_csv(f_dir / "trivial.csv")
        if triv is not None:
            r["triv_eq_orig"], _ = identical_rows(triv, o_triv) if o_triv is not None else (np.nan, 0)
            cd = triv.duration_s.reindex(dur_utts)
            hd = pd.Series(durs).reindex(dur_utts)
            r["triv_dur_stale"] = int(((cd - hd).abs() > 0.02).sum())
            r["triv_cache_t"] = mtime(f_dir / "trivial.csv")
        ege = load_csv(f_dir / "egemaps.csv")
        if ege is not None and o_ege is not None:
            r["ege_eq_orig"], r["ege_n"] = identical_rows(ege, o_ege)
            r["ege_cache_t"] = mtime(f_dir / "egemaps.csv")
        w = sorted(f_dir.glob("wavlm_*.npz"))
        if w and o_wlm is not None:
            wl = load_npz_layer(w[0])
            r["wlm_eq_orig"], r["wlm_n"] = identical_rows(wl, o_wlm)
            r["wlm_cache_t"] = mtime(w[0])
        n_fp = 0
        for cp, ids in ((f_dir / "trivial.csv", None if triv is None else triv.index),
                        (f_dir / "egemaps.csv", None if ege is None else ege.index),
                        (EXP / "markers" / "_cache" / f"{d.tag}.csv", None),
                        (hyp / d.tag / "text", None)):
            if not cp.exists():
                continue
            if ids is None:
                ids = read_kaldi(cp) if cp.name == "text" else load_csv(cp).index
            n_fp += len(stale_cached(d, cp, ids))
        for cp in w:
            n_fp += len(stale_cached(d, cp, list(np.load(cp, allow_pickle=False)["utts"])))
        r["rows_fingerprint_mismatch"] = n_fp
        tx = hyp / d.tag / "text"
        if tx.exists() and o_txt:
            a = read_kaldi(tx)
            c = [u for u in a if u in o_txt]
            r["txt_same_as_orig"] = round(np.mean([a[u] == o_txt[u] for u in c]), 3) if c else np.nan
            r["txt_cache_t"] = mtime(tx)
        rows.append(r)

    if not rows:
        print("no anonymized systems found")
        return
    t = pd.DataFrame(rows).set_index("system")
    flags = []
    for s, r in t.iterrows():
        if r.get("to_orig_audio", 0):
            flags.append(f"{s}: {int(r.to_orig_audio)} wav.scp entries are the ORIGINAL files")
        if r.get("audio_identical", 0) or r.get("audio_corr>0.99", 0):
            flags.append(f"{s}: {int(r['audio_identical'])} identical + {int(r['audio_corr>0.99'])} near-identical "
                         f"of {int(r.audio_checked)} sampled files")
        for c in ("triv_eq_orig", "ege_eq_orig", "wlm_eq_orig"):
            if pd.notna(r.get(c)) and r.get(c, 0) > 0:
                flags.append(f"{s}: {int(r[c])} cached {c.split('_')[0]} feature rows equal the original's")
        if pd.notna(r.get("rows_fingerprint_mismatch")) and r.rows_fingerprint_mismatch > 0:
            flags.append(f"{s}: {int(r.rows_fingerprint_mismatch)} cached rows (features/markers/transcripts) do not "
                         f"match their audio file or predate fingerprints: recomputed on the next evaluator run")
        if pd.notna(r.get("triv_dur_stale")) and r.triv_dur_stale > 0:
            flags.append(f"{s}: {int(r.triv_dur_stale)} cached durations disagree with the audio (stale cache)")
        for c in ("triv_cache_t", "ege_cache_t", "wlm_cache_t", "txt_cache_t"):
            if pd.notna(r.get(c)) and pd.notna(r.audio_newest) and r[c] < r.audio_newest:
                flags.append(f"{s}: {c[:-2]} written {fmt_t(r[c])}, before the newest audio file {fmt_t(r.audio_newest)}")
    for c in [c for c in t.columns if c.endswith("_t") or c == "audio_newest"]:
        t[c] = t[c].map(fmt_t)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(t.to_string())
    print("\nFLAGS:" if flags else "\nFLAGS: none")
    for f in flags:
        print("  " + f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--n_audio", type=int, default=100, help="files per system decoded and compared with the original")
    ap.add_argument("--n_headers", type=int, default=300,
                    help="files per system whose header duration / mtime is checked against the caches")
    ap.add_argument("--asr_tag", default="whisper-large-v3")
    args = ap.parse_args()
    enter_repo()
    for ds in args.datasets:
        check_dataset(ds, args)


if __name__ == "__main__":
    main()
