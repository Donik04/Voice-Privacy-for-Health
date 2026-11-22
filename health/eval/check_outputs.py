#!/usr/bin/env python3
"""Evaluator 5: sanity checks on anonymizer output, before any other evaluation.

For the original data and every anonymized copy data/<dataset>_<system>/ it checks
    counts        utterances expected / present / missing / extra
    files         unreadable, NaN/Inf samples, sample rate != 16 kHz, multi-channel
    signal        silent (RMS < --silent_db dBFS or peak < 1e-4), clipped (> 1 % of samples at full scale)
    duration      anonymized / original duration ratio (TTS systems re-time speech; flagged outside 0.5-2)
    metadata      utt2spk identical to the original (ASV trial lists rely on it), spk2gender, utt2lang present

Writes exp/health_eval/checks/<dataset>/{summary.csv, problems.csv, durations.csv}.
Exit status 1 when any system FAILs (missing > --max_missing, unreadable / NaN files,
silent > --max_silent), so run_eval.sh stops before the expensive evaluators. Use --no_fail to only report.

    python health/eval/check_outputs.py torgo_sentence saarb_phrase
    python health/eval/check_outputs.py torgo_sentence --systems BM1 mcadams
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import (EXP, ORIG, TARGET_SR, add_common_args, discover_systems, enter_repo, load_labels, log,
                    original, read_kaldi, write_csv)


def probe(path, silent_db):
    import soundfile as sf
    r = {"exists": path.exists(), "readable": False, "sr": np.nan, "channels": np.nan, "duration": np.nan,
         "nan": False, "peak": np.nan, "rms_db": np.nan, "clip_frac": np.nan, "silent": False, "error": ""}
    if not r["exists"]:
        r["error"] = "missing file"
        return r
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        r["error"] = f"unreadable: {e}"[:200]
        return r
    r.update(readable=True, sr=sr, channels=x.shape[1], duration=len(x) / sr if sr else np.nan)
    if x.size == 0:
        r.update(silent=True, error="empty")
        return r
    if not np.isfinite(x).all():
        r["nan"] = True
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    m = x.mean(axis=1)
    peak = float(np.abs(m).max())
    rms = float(np.sqrt(np.mean(m.astype("float64") ** 2)))
    r["peak"] = peak
    r["rms_db"] = 20 * np.log10(rms) if rms > 0 else -np.inf
    r["clip_frac"] = float(np.mean(np.abs(x) >= 0.999))
    r["silent"] = bool(peak < 1e-4 or r["rms_db"] < silent_db)
    return r


def check_dir(d, ref_utts, ref_dur, ref_utt2spk, args):
    with ThreadPoolExecutor(args.jobs) as ex:
        res = dict(zip(d.wav, ex.map(lambda u: probe(d.wav[u], args.silent_db), d.wav)))
    present = [u for u in ref_utts if u in d.wav]
    missing = [u for u in ref_utts if u not in d.wav]
    extra = [u for u in d.wav if u not in ref_utts]
    df = pd.DataFrame.from_dict(res, orient="index")
    df.index.name = "utt"
    df["ref_duration"] = pd.Series(ref_dur)
    df["dur_ratio"] = df["duration"] / df["ref_duration"]
    spk_bad = [u for u in present if d.utt2spk and d.utt2spk.get(u) != ref_utt2spk.get(u)]

    ok = df[df.readable]
    ratio = df.loc[df.index.isin(present), "dur_ratio"].dropna()
    s = {
        "system": d.name, "dir": str(d.path.name),
        "n_expected": len(ref_utts), "n_present": len(present), "n_missing": len(missing), "n_extra": len(extra),
        "n_unreadable": int((~df.readable).sum()), "n_nan": int(df.nan.sum()), "n_silent": int(df.silent.sum()),
        "n_clipped": int((ok.clip_frac > 0.01).sum()),
        "n_sr_not_16k": int((ok.sr != TARGET_SR).sum()), "n_multichannel": int((ok.channels > 1).sum()),
        "hours": round(float(ok.duration.sum()) / 3600, 3),
        "dur_ratio_median": round(float(ratio.median()), 3) if len(ratio) else np.nan,
        "dur_ratio_p5": round(float(ratio.quantile(0.05)), 3) if len(ratio) else np.nan,
        "dur_ratio_p95": round(float(ratio.quantile(0.95)), 3) if len(ratio) else np.nan,
        "n_dur_out_of_range": int(((ratio < 0.5) | (ratio > 2.0)).sum()),
        "rms_db_median": round(float(ok.rms_db[np.isfinite(ok.rms_db)].median()), 1) if len(ok) else np.nan,
        "n_utt2spk_mismatch": len(spk_bad) if d.utt2spk else -1,
        "has_spk2gender": (d.path / "spk2gender").exists(), "has_utt2lang": (d.path / "utt2lang").exists(),
    }
    fails, warns = [], []
    # B4/NAC records which proxy-voice mapping made its outputs (anonymization/pipelines/nac/data.py):
    # one voice per utterance (the study's convention for every system) or one per speaker
    s["voice_mapping"] = ""
    stamp = d.path / ".nac_voice_mapping.json"
    if stamp.exists():
        try:
            st = json.loads(stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st = {}
        mf = str(st.get("mapping_file", st.get("voices", "")))
        level = "spk" if "_spk_seed" in mf else ("utt" if ("_utt_seed" in mf or "per utterance" in mf) else "?")
        s["voice_mapping"] = f"{level} ({mf})"
        if level != "utt":
            warns.append(f"NAC voices per {level}, not per utterance like the other systems")
    elif d.name == "B4":
        warns.append("no NAC voice-mapping stamp: voice level (spk/utt) of these outputs unknown")
    if s["n_expected"] and s["n_missing"] / s["n_expected"] > args.max_missing:
        fails.append(f"{s['n_missing']} missing")
    elif s["n_missing"]:
        warns.append(f"{s['n_missing']} missing")
    if s["n_unreadable"]:
        fails.append(f"{s['n_unreadable']} unreadable")
    if s["n_nan"]:
        fails.append(f"{s['n_nan']} NaN/Inf")
    if s["n_present"] and s["n_silent"] / max(s["n_present"], 1) > args.max_silent:
        fails.append(f"{s['n_silent']} silent")
    elif s["n_silent"]:
        warns.append(f"{s['n_silent']} silent")
    if s["n_utt2spk_mismatch"] > 0:
        fails.append(f"{s['n_utt2spk_mismatch']} utt2spk != original")
    if not s["has_spk2gender"]:
        warns.append("no spk2gender (ASV needs it)")
    for k, msg in (("n_extra", "extra utts"), ("n_clipped", "clipped"), ("n_sr_not_16k", "sr != 16k"),
                   ("n_multichannel", "multi-channel"), ("n_dur_out_of_range", "duration ratio outside 0.5-2")):
        if s[k]:
            warns.append(f"{s[k]} {msg}")
    s["status"] = "FAIL" if fails else ("WARN" if warns else "OK")
    s["notes"] = "; ".join(fails + warns)

    flags = df[(~df.readable) | df.nan | df.silent | (df.clip_frac > 0.01) | (df.sr != TARGET_SR)
               | (df.dur_ratio < 0.5) | (df.dur_ratio > 2.0)].copy()
    for u in missing:
        flags.loc[u, "error"] = "missing from wav.scp"
    for u in spk_bad:
        flags.loc[u, "error"] = f"utt2spk {d.utt2spk.get(u)} != {ref_utt2spk.get(u)}"
    flags.insert(0, "system", d.name)
    return s, flags.reset_index(), df[["duration", "dur_ratio"]].rename(columns=lambda c: f"{d.name}:{c}")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--silent_db", type=float, default=-60.0)
    ap.add_argument("--max_missing", type=float, default=0.01, help="FAIL above this missing fraction")
    ap.add_argument("--max_silent", type=float, default=0.02, help="FAIL above this silent fraction")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no_fail", action="store_true", help="always exit 0")
    args = ap.parse_args()
    enter_repo()

    any_fail = False
    for ds in args.datasets:
        orig = original(ds)
        labels = load_labels(ds)
        ref_utts = list(orig.wav)
        systems = discover_systems(ds, args.systems, args.exclude)
        log(f"{ds}: {len(ref_utts)} utts, systems found: {', '.join(systems) or 'none'}")
        if not systems:
            log(f"WARNING {ds}: no anonymized outputs under data/{ds}_*/")

        # durations of the original: measured, so the ratio is exact
        s0, f0, dur0 = check_dir(orig, ref_utts, {}, orig.utt2spk, args)
        ref_dur = dur0[f"{ORIG}:duration"].to_dict()
        s0.update(dur_ratio_median=np.nan, dur_ratio_p5=np.nan, dur_ratio_p95=np.nan, n_dur_out_of_range=0)
        n_lab = sum(1 for u in ref_utts if u in labels and labels[u]["label"] is not None)
        if n_lab < len(ref_utts):
            s0["notes"] = (s0["notes"] + "; " if s0["notes"] else "") + f"{len(ref_utts) - n_lab} utts without label"
        summaries, flags, durs = [s0], [f0], [dur0]
        for name, d in systems.items():
            s, f, dd = check_dir(d, ref_utts, ref_dur, orig.utt2spk, args)
            summaries.append(s); flags.append(f); durs.append(dd)

        out = EXP / "checks" / ds
        summ = pd.DataFrame(summaries)
        write_csv(summ, out / "summary.csv")
        write_csv(pd.concat(flags, ignore_index=True), out / "problems.csv")
        write_csv(pd.concat(durs, axis=1).reset_index(), out / "durations.csv")
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 80):
            print(summ[["system", "n_expected", "n_present", "n_missing", "n_silent", "n_unreadable",
                        "hours", "dur_ratio_median", "status", "notes"]].to_string(index=False))
        any_fail |= bool((summ.status == "FAIL").any())

    if any_fail and not args.no_fail:
        log("at least one system FAILED the checks (see notes above). Fix or rerun with --no_fail.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
