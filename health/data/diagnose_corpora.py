#!/usr/bin/env python3
"""Diagnose the raw corpora before deciding how to prepare them for the anonymizers.

Reads the original downloads (not the manifests), so layout surprises show up too.

Every audio file: size, readable or not, sample rate, channels, sample format, duration, peak and
RMS level, clipping, DC offset, leading/trailing silence and speech ratio (simple energy detector).

Corpus-specific checks:
  TORGO         speakers / sessions / sub-folders, head vs array mic per utterance, prompt coverage
                and prompt types, durations per task and label
  Saarbruecken  overview.csv vs files on disk, recordings listed in several categories, speakers with
                several sessions, label/category consistency, files per recording, durations per kind
  Androids      reading / full interviews / interview clips, label + gender parsed from file names
  Italian PVS   files per task code (B1, D1, VA1, ...) x group, speakers per group
  --extra NAME=DIR   any other corpus: generic inventory grouped by sub-folder

Writes  <out>/<corpus>_files.csv   one row per audio file (sort/filter it to find bad files)
        <out>/report.txt           the summary (also printed)

Reads every file (~25 GB), so run it on a compute node, from the repo root:
    C=datasets/corpora
    srun -p <cpu partition> -c 16 --mem 16G -t 2:00:00 python health/data/diagnose_corpora.py \
        --torgo $C/TORGO --saarb $C/Saarbruecken --androids $C/Androids-Corpus --italian $C/Italian-PVS
Header-only quick pass (no levels/silence; .nsp files are still read in full): add --headers_only
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_corpus import read_nsp  # noqa: E402  (same NSP reader the pipeline uses)

AUDIO_EXT = {".wav", ".nsp", ".flac", ".mp3", ".ogg", ".m4a", ".aif", ".aiff", ".sph"}
SPK = re.compile(r"^([FM])(C?)(\d+)$")
STAT_COLS = ["path", "ext", "bytes", "status", "error", "sr", "channels", "subtype", "dur",
             "peak_db", "rms_db", "clip_frac", "dc", "lead_sil", "trail_sil", "speech_ratio"]
REPORT = []


def out(line=""):
    print(line)
    REPORT.append(line)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def db(v):
    return round(20 * np.log10(max(v, 1e-10)), 1)


# ------------------------------------------------------------------ per-file analysis
def analyze(job):
    path, headers_only = job
    p = Path(path)
    r = dict.fromkeys(STAT_COLS, "")
    r.update(path=path, ext=p.suffix.lower(), bytes=p.stat().st_size, status="ok")
    if r["bytes"] == 0:
        r["status"] = "empty"
        return r
    try:
        if r["ext"] == ".nsp":
            x, sr = read_nsp(p)
            r.update(channels=1, subtype="PCM_16 (nsp)")
        else:
            info = sf.info(path)
            sr = info.samplerate
            r.update(channels=info.channels, subtype=info.subtype)
            if headers_only:
                r.update(sr=sr, dur=round(info.frames / sr, 3) if sr else "")
                if info.frames == 0:
                    r["status"] = "no_samples"
                return r
            x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # report, never crash
        r.update(status="unreadable", error=re.sub(r"'[^']*'", "<file>", str(e))[:200])
        return r
    n = x.shape[0]
    r.update(sr=sr, dur=round(n / sr, 3))
    if n == 0:
        r["status"] = "no_samples"
        return r
    if headers_only:
        return r
    m = x.mean(axis=1).astype(np.float64)
    r["peak_db"] = db(float(np.abs(x).max()))
    r["rms_db"] = db(float(np.sqrt(np.mean(m ** 2))))
    r["clip_frac"] = round(float((np.abs(x) >= 0.999).any(axis=1).mean()), 5)
    r["dc"] = round(float(m.mean()), 5)
    # energy detector: 25 ms frames, 10 ms hop, active = within 35 dB of the loudest frame (and > -60 dBFS)
    win, hop = int(0.025 * sr), int(0.010 * sr)
    if n >= win and hop > 0:
        cs = np.concatenate([[0.0], np.cumsum(m ** 2)])
        st = np.arange(0, n - win + 1, hop)
        e = 10 * np.log10((cs[st + win] - cs[st]) / win + 1e-12)
        act = e > max(e.max() - 35, -60)
        idx = np.flatnonzero(act)
        if idx.size:
            r.update(lead_sil=round(idx[0] * hop / sr, 2),
                     trail_sil=round((len(e) - 1 - idx[-1]) * hop / sr, 2),
                     speech_ratio=round(float(act.mean()), 3))
        else:
            r.update(lead_sil=r["dur"], trail_sil=0, speech_ratio=0)
    return r


def scan(root, args, tag):
    """All audio files under root -> list of stat dicts; also prints an extension inventory."""
    audio, other, total = [], Counter(), 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            f = Path(dp) / fn
            total += f.stat().st_size
            (audio.append(str(f)) if f.suffix.lower() in AUDIO_EXT else other.update([f.suffix.lower() or fn]))
    ext = Counter(Path(a).suffix.lower() for a in audio)
    out(f"root: {root}   {total / 1e9:.1f} GB on disk")
    out(f"audio files: {len(audio)}  {dict(ext)}")
    out(f"other files: {dict(other.most_common(12))}")
    print(f"[{tag}] analysing {len(audio)} files with {args.workers} workers ...", file=sys.stderr)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(analyze, [(a, args.headers_only) for a in sorted(audio)], chunksize=32)):
            rows.append(r)
            if (i + 1) % 2000 == 0:
                print(f"[{tag}]   {i + 1}/{len(audio)}", file=sys.stderr)
    return rows


# ------------------------------------------------------------------ report helpers
def pct(vals, unit=""):
    v = np.array([num(x) for x in vals], float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return "n=0"
    q = np.percentile(v, [0, 5, 50, 95, 100])
    return (f"n={v.size:<6} min {q[0]:.2f}  p5 {q[1]:.2f}  median {q[2]:.2f}  p95 {q[3]:.2f}  "
            f"max {q[4]:.2f}{unit}   total {v.sum() / 3600:.2f} h" if unit == " s" else
            f"n={v.size:<6} min {q[0]:.2f}  p5 {q[1]:.2f}  median {q[2]:.2f}  p95 {q[3]:.2f}  max {q[4]:.2f}{unit}")


FLAGS = [
    ("clipped (>0.1% of samples at full scale)", lambda r: num(r["clip_frac"]) > 0.001),
    ("quiet (peak < -30 dBFS)", lambda r: num(r["peak_db"]) < -30),
    ("near-silent (peak < -50 dBFS)", lambda r: num(r["peak_db"]) < -50),
    ("low speech ratio (< 20% active frames)", lambda r: num(r["speech_ratio"]) < 0.2),
    ("leading silence > 2 s", lambda r: num(r["lead_sil"]) > 2),
    ("trailing silence > 2 s", lambda r: num(r["trail_sil"]) > 2),
    ("DC offset > 0.01", lambda r: abs(num(r["dc"])) > 0.01),
    ("shorter than 0.3 s", lambda r: num(r["dur"]) < 0.3),
    ("longer than 30 s", lambda r: num(r["dur"]) > 30),
]


def audio_block(rows, title, indent="  "):
    out(f"{title}  ({len(rows)} files)")
    if not rows:
        return
    def line(name, text):
        out(f"{indent}{name:<14}{text}")

    line("status", dict(Counter(r["status"] for r in rows)))
    ok = [r for r in rows if r["status"] == "ok"]
    line("sample rate", dict(Counter(r["sr"] for r in ok)))
    line("channels", f"{dict(Counter(r['channels'] for r in ok))}   format {dict(Counter(r['subtype'] for r in ok))}")
    line("duration", pct([r["dur"] for r in ok], " s"))
    if ok and ok[0]["peak_db"] != "":
        line("peak dBFS", pct([r["peak_db"] for r in ok]))
        line("RMS dBFS", pct([r["rms_db"] for r in ok]))
        line("speech ratio", pct([r["speech_ratio"] for r in ok]))
        line("lead silence", pct([r["lead_sil"] for r in ok]) + " s")
        line("trail silence", pct([r["trail_sil"] for r in ok]) + " s")
    flagged = [(name, sum(f(r) for r in ok)) for name, f in FLAGS]
    flagged = [f"{name}: {n}" for name, n in flagged if n]
    if flagged:
        line("flags", ("\n" + indent + " " * 14).join(flagged))


def write_csv(rows, path, extra_cols):
    cols = extra_cols + STAT_COLS
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    out(f"per-file table: {path}")


# ------------------------------------------------------------------ TORGO
def task_of(prompt):
    if ".jpg" in prompt.lower():
        return "description"
    return "word" if len(prompt.split()) <= 1 else "sentence"


def torgo(root, args):
    out("=" * 100)
    out("TORGO")
    out("=" * 100)
    rows = scan(root, args, "TORGO")
    for r in rows:
        parts = Path(r["path"]).relative_to(root).parts
        r["speaker"] = next((x for x in parts if SPK.match(x)), "")
        r["session"] = next((x for x in parts if x.startswith("Session")), "")
        r["mic"] = Path(r["path"]).parent.name
        r["utt"] = Path(r["path"]).stem
        r["label"] = "" if not r["speaker"] else ("control" if SPK.match(r["speaker"]).group(2) else "dysarthric")

    # layout
    out()
    out("layout")
    sess_dirs = sorted({Path(r["path"]).parent.parent for r in rows if r["session"]})
    sub = Counter(d.name for s in sess_dirs for d in s.iterdir())
    out(f"  {len(sess_dirs)} session folders; entries inside them: {dict(sub)}")
    depth = Counter(len(Path(r["path"]).relative_to(root).parts) for r in rows)
    out(f"  path depth below root: {dict(depth)}   e.g. {Path(rows[0]['path']).relative_to(root) if rows else '-'}")
    stray = [r for r in rows if not (r["speaker"] and r["session"])]
    if stray:
        out(f"  {len(stray)} audio files outside <speaker>/Session*/ (e.g. {stray[0]['path']})")

    # speakers
    out()
    out("speakers")
    out(f"  {'spk':6} {'label':10} {'sessions':>8} {'headMic':>8} {'arrayMic':>8} {'bad head':>8} {'bad array':>9}")
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    for spk in sorted(s for s in by_spk if s):
        rs = by_spk[spk]
        hm = [r for r in rs if r["mic"] == "wav_headMic"]
        am = [r for r in rs if r["mic"] == "wav_arrayMic"]
        out(f"  {spk:6} {rs[0]['label']:10} {len({r['session'] for r in rs}):>8} {len(hm):>8} {len(am):>8} "
            f"{sum(r['status'] != 'ok' for r in hm):>8} {sum(r['status'] != 'ok' for r in am):>9}")

    # audio per mic
    out()
    for mic in sorted({r["mic"] for r in rows}):
        audio_block([r for r in rows if r["mic"] == mic], f"audio: {mic}")
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        errs = Counter(r["error"] or r["status"] for r in bad)
        out(f"  problems by type: {dict(errs.most_common(5))}")

    # utterances: head/array pairing + prompts
    out()
    out("utterances (one per <speaker>/<session>/<NNNN>; head mic preferred)")
    utts = defaultdict(dict)
    for r in rows:
        if r["mic"] in ("wav_headMic", "wav_arrayMic"):
            utts[(r["speaker"], r["session"], r["utt"])][r["mic"]] = r
    pair, chosen = Counter(), []
    for key, mics in utts.items():
        h, a = mics.get("wav_headMic"), mics.get("wav_arrayMic")
        hok, aok = h is not None and h["status"] == "ok", a is not None and a["status"] == "ok"
        pair[("head ok" if hok else "head missing" if h is None else "head BAD") + " / " +
             ("array ok" if aok else "array missing" if a is None else "array BAD")] += 1
        if hok or aok:
            chosen.append((key, h if hok else a))
    for k, n in pair.most_common():
        out(f"  {k:30} {n}")

    prompt_type, examples, kept = Counter(), defaultdict(list), []
    for (spk, sess, utt), r in chosen:
        ptxt = Path(r["path"]).parent.parent / "prompts" / f"{utt}.txt"
        if not ptxt.exists():
            prompt_type["no prompt file"] += 1
            continue
        p = " ".join(ptxt.read_text(encoding="utf-8", errors="replace").split())
        if not p:
            t = "empty prompt"
        elif p.lower().startswith("xxx"):
            t = "xxx (unusable)"
        elif "[" in p or "]" in p:
            t = "bracketed instruction"
        else:
            t = task_of(p)
        prompt_type[t] += 1
        if len(examples[t]) < 6 and p not in examples[t]:
            examples[t].append(p)
        if t in ("word", "sentence", "description", "bracketed instruction"):
            kept.append({**r, "task": t, "prompt": p})
    out()
    out("prompts of usable utterances")
    for t, n in prompt_type.most_common():
        ex = "; ".join(e[:40] for e in examples[t][:4])
        out(f"  {t:24} {n:6}   e.g. {ex}")

    out()
    out("durations of usable utterances, by task and label")
    for t in ("sentence", "word", "description", "bracketed instruction"):
        for lab in ("dysarthric", "control"):
            sel = [r for r in kept if r["task"] == t and r["label"] == lab]
            if sel:
                out(f"  {t:22} {lab:10} spk={len({r['speaker'] for r in sel}):<3} {pct([r['dur'] for r in sel], ' s')}")
    out()
    out("prompt overlap (same text read by several speakers)")
    spk_per_prompt = defaultdict(set)
    for r in kept:
        if r["task"] in ("word", "sentence"):
            spk_per_prompt[(r["task"], r["prompt"].lower().strip(".?!"))].add(r["speaker"])
    for t in ("sentence", "word"):
        cnt = [len(s) for (tt, _), s in spk_per_prompt.items() if tt == t]
        if cnt:
            out(f"  {t:9} {len(cnt)} distinct prompts; read by >= 10 speakers: {sum(c >= 10 for c in cnt)}, "
                f">= 5: {sum(c >= 5 for c in cnt)}, only 1: {sum(c == 1 for c in cnt)}")

    out()
    write_csv(rows, Path(args.out) / "torgo_files.csv", ["speaker", "label", "session", "mic", "utt"])


# ------------------------------------------------------------------ Saarbruecken
def read_overview(path):
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    return list(csv.DictReader(raw.splitlines(), dialect=dialect)), dialect.delimiter


def age(birth, rec):
    try:
        b, r = date.fromisoformat(birth.strip()), date.fromisoformat(rec.strip())
        return r.year - b.year - ((r.month, r.day) < (b.month, b.day))
    except ValueError:
        return None


def saarb_kind(name):
    k = name.split("-", 1)[1] if "-" in name else name
    if "egg" in k:
        return "EGG channel"
    if k == "phrase":
        return "phrase"
    if k in ("a_n", "i_n", "u_n"):
        return "vowel, normal pitch"
    if k == "iau":
        return "vowel sequence iau"
    if re.fullmatch(r"[aiu]_(l|h|lhl)", k):
        return "vowel, low/high/glide"
    return "other"


def saarbruecken(root, args):
    out("=" * 100)
    out("SAARBRUECKEN")
    out("=" * 100)
    rows = scan(root, args, "Saarb")
    files_by_rid = defaultdict(list)
    for r in rows:
        p = Path(r["path"])
        r["recording"] = p.stem.split("-")[0]
        r["kind"] = saarb_kind(p.stem)
        r["category"] = p.relative_to(root).parts[0]
        files_by_rid[r["recording"]].append(r)

    out()
    out("overview.csv files")
    listed = defaultdict(list)  # rid -> [(category, row)]
    for ov in sorted(root.rglob("overview.csv")):
        recs, delim = read_overview(ov)
        cat = ov.parent.name
        typ = Counter(x.get("AufnahmeTyp", "?").strip() for x in recs)
        out(f"  {str(ov.relative_to(root)):55} rows={len(recs):5}  delimiter={delim!r}  AufnahmeTyp={dict(typ)}")
        for x in recs:
            listed[x.get("AufnahmeID", "").strip()].append((cat, x))
    if listed:
        first = next(iter(listed.values()))[0][1]
        out(f"  columns: {list(first.keys())}")

    out()
    out("recordings")
    on_disk = set(files_by_rid)
    out(f"  listed in overview.csv: {len(listed)}   with audio on disk: {len(on_disk)}   "
        f"listed but no audio: {len(set(listed) - on_disk)}   audio but not listed: {len(on_disk - set(listed))}")
    multi = {rid: v for rid, v in listed.items() if len(v) > 1}
    out(f"  listed in several categories (several diagnoses): {len(multi)}")
    mismatch = sum(1 for v in listed.values() for cat, x in v
                   if (cat.lower() == "healthy") != (x.get("AufnahmeTyp", "").strip().lower() == "n"))
    out(f"  category vs AufnahmeTyp disagreements: {mismatch}")

    spk_recs, spk_typ, spk_g, ages = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(list)
    for rid, v in listed.items():
        cat, x = v[0]
        s = x.get("SprecherID", "").strip()
        spk_recs[s].add(rid)
        spk_typ[s].add(x.get("AufnahmeTyp", "").strip().lower())
        spk_g[s].add(x.get("Geschlecht", "").strip().lower())
        a = age(x.get("Geburtsdatum", ""), x.get("AufnahmeDatum", ""))
        if a is not None:
            ages["healthy" if x.get("AufnahmeTyp", "").strip().lower() == "n" else "pathological"].append(a)
    out(f"  speakers: {len(spk_recs)}   with >1 recording: {sum(len(v) > 1 for v in spk_recs.values())}   "
        f"both healthy and pathological recordings: {sum(len(v) > 1 for v in spk_typ.values())}   "
        f"inconsistent gender: {sum(len(v) > 1 for v in spk_g.values())}")
    out(f"  gender values: {dict(Counter(g for v in spk_g.values() for g in v))}")
    for k, v in ages.items():
        out(f"  age {k:13} {pct(v)}")

    out()
    out("per category (recordings with audio on disk)")
    out(f"  {'category':30} {'recs':>5} {'spk':>5} {'m':>4} {'f':>4} {'phrase':>7} {'a/i/u_n':>8}")
    for cat in sorted({c for v in listed.values() for c, _ in v}):
        rids = [rid for rid, v in listed.items() if any(c == cat for c, _ in v) and rid in on_disk]
        xs = [next(x for c, x in listed[rid] if c == cat) for rid in rids]
        fs = [f for rid in rids for f in files_by_rid[rid] if f["status"] == "ok"]
        g = Counter(x.get("Geschlecht", "").strip().lower()[:1] for x in xs)
        out(f"  {cat:30} {len(rids):>5} {len({x.get('SprecherID') for x in xs}):>5} {g.get('m', 0):>4} "
            f"{g.get('w', 0) + g.get('f', 0):>4} {sum(f['kind'] == 'phrase' for f in fs):>7} "
            f"{sum(f['kind'] == 'vowel, normal pitch' for f in fs):>8}")

    out()
    out("files per recording")
    per = Counter(tuple(sorted(Counter(f["kind"] for f in fs).items())) for fs in files_by_rid.values())
    for k, n in per.most_common(5):
        out(f"  {n:5} recordings have {dict(k)}")

    out()
    for kind in sorted({r["kind"] for r in rows}):
        audio_block([r for r in rows if r["kind"] == kind], f"audio: {kind}")
    out()
    write_csv(rows, Path(args.out) / "saarbruecken_files.csv", ["category", "recording", "kind"])


# ------------------------------------------------------------------ Androids
ANDR = re.compile(r"(\d+)_([PCX])([MF])(\d+)_(\d|x)", re.IGNORECASE)  # education 'x' = unknown


def androids(root, args):
    out("=" * 100)
    out("ANDROIDS")
    out("=" * 100)
    rows = scan(root, args, "Androids")
    for r in rows:
        p = Path(r["path"])
        parts = p.relative_to(root).parts
        r["group"] = "Interview-Task/audio_clip" if "audio_clip" in parts else "/".join(parts[:-1])
        m = ANDR.search(p.name) or ANDR.search(p.parent.name)
        r["speaker"] = f"{m.group(1)}_{m.group(2).upper()}" if m else ""
        r["label"] = {"P": "depressed", "C": "control"}.get(m.group(2).upper(), "?") if m else "unparsed"
        r["gender"] = m.group(3).upper() if m else ""
    out()
    for g in sorted({r["group"] for r in rows}):
        sel = [r for r in rows if r["group"] == g]
        audio_block(sel, f"audio: {g}")
        for lab in ("depressed", "control", "unparsed"):
            s = [r for r in sel if r["label"] == lab and r["status"] == "ok"]
            if s:
                out(f"    {lab:10} spk={len({r['speaker'] for r in s}):<3} "
                    f"M/F={sum(r['gender'] == 'M' for r in s)}/{sum(r['gender'] == 'F' for r in s)} files  "
                    f"{pct([r['dur'] for r in s], ' s')}")
    clip_spk = {r["speaker"] for r in rows if r["group"].endswith("audio_clip")}
    full_spk = {r["speaker"] for r in rows if r["group"].startswith("Interview-Task/audio/")}
    read_spk = {r["speaker"] for r in rows if r["group"].startswith("Reading-Task")}
    out()
    out(f"speakers: reading {len(read_spk)}, interview (full) {len(full_spk)}, interview (clips) {len(clip_spk)}, "
        f"in both reading and interview clips {len(read_spk & clip_spk)}")
    out()
    write_csv(rows, Path(args.out) / "androids_files.csv", ["group", "speaker", "label", "gender"])


# ------------------------------------------------------------------ Italian PVS
def italian(root, args):
    out("=" * 100)
    out("ITALIAN PVS")
    out("=" * 100)
    rows = scan(root, args, "ItalianPVS")
    for r in rows:
        p = Path(r["path"])
        parts = p.relative_to(root).parts
        r["group"] = parts[0]
        # speaker = folder holding the wavs (the PD group has an extra 1-5/, 6-10/ ... level);
        # file names are not usable as ids: the young controls' files share one code; names repeat
        # across PD sub-folders, so the id keeps the sub-folder (e.g. "1-5/Roberto R")
        r["speaker"] = "/".join(parts[1:-1])
        m = re.match(r"([A-Za-z]+\d*)", p.name)
        r["code"] = m.group(1).upper() if m else "?"
    out("  task codes are defined in each group's 'FILE CODES.xlsx'")
    out()
    codes = sorted({r["code"] for r in rows})
    groups = sorted({r["group"] for r in rows})
    out("files per task code and group (speakers in brackets)")
    out(f"  {'code':6}" + "".join(f"{g[:28]:>30}" for g in groups))
    for c in codes:
        cells = []
        for g in groups:
            s = [r for r in rows if r["code"] == c and r["group"] == g]
            cells.append(f"{len(s)} ({len({r['speaker'] for r in s})})" if s else "-")
        out(f"  {c:6}" + "".join(f"{x:>30}" for x in cells))
    out(f"  {'spk':6}" + "".join(f"{len({r['speaker'] for r in rows if r['group'] == g}):>30}" for g in groups))
    out()
    for c in codes:
        audio_block([r for r in rows if r["code"] == c], f"audio: {c}")
    dup = Counter((r["speaker"], r["code"]) for r in rows)
    dup = {k: n for k, n in dup.items() if n > 1}
    if dup:
        out(f"  speaker/code pairs with more than one file: {len(dup)}  e.g. {list(dup)[:3]}")
    out()
    write_csv(rows, Path(args.out) / "italian_pvs_files.csv", ["group", "speaker", "code"])


# ------------------------------------------------------------------ generic
def generic(name, root, args):
    out("=" * 100)
    out(name.upper())
    out("=" * 100)
    rows = scan(root, args, name)
    for r in rows:
        parts = Path(r["path"]).relative_to(root).parts
        r["group"] = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else ".")
    out()
    for g in sorted({r["group"] for r in rows}):
        audio_block([r for r in rows if r["group"] == g], f"audio: {g}")
    out()
    write_csv(rows, Path(args.out) / f"{name}_files.csv", ["group"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torgo", type=Path)
    ap.add_argument("--saarb", type=Path)
    ap.add_argument("--androids", type=Path)
    ap.add_argument("--italian", type=Path, help="Italian Parkinson's Voice and Speech (Italian-PVS)")
    ap.add_argument("--extra", action="append", default=[], help="NAME=DIR, generic checks (repeatable)")
    ap.add_argument("--out", default="health/diagnostics")
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", min(8, os.cpu_count() or 1))))
    ap.add_argument("--headers_only", action="store_true")
    args = ap.parse_args()
    named = [("--torgo", args.torgo, torgo), ("--saarb", args.saarb, saarbruecken),
             ("--androids", args.androids, androids), ("--italian", args.italian, italian)]
    if not (any(d for _, d, _ in named) or args.extra):
        ap.error("give at least one of --torgo, --saarb, --androids, --italian, --extra")
    for flag, d, _ in named:
        if d and not d.is_dir():
            sys.exit(f"{flag} {d}: not a directory")
    Path(args.out).mkdir(parents=True, exist_ok=True)

    for _, d, fn in named:
        if d:
            out()
            fn(d.resolve(), args)
    for e in args.extra:
        name, _, d = e.partition("=")
        out()
        generic(re.sub(r"\W+", "_", name), Path(d).resolve(), args)

    rep = Path(args.out) / "report.txt"
    rep.write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    print(f"\nreport written to {rep}")


if __name__ == "__main__":
    main()
