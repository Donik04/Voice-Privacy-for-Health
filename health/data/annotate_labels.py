#!/usr/bin/env python3
"""Add analysis columns and subset lists to existing data dirs WITHOUT changing them otherwise.

The anonymized outputs (data/<dataset>_<system>/) are keyed by the utterance ids of data/<dataset>/, so the
data dirs must never be rebuilt with different ids. Everything Milestone 1 found wrong with the analysis sets
is therefore fixed here as columns of data/<dataset>/labels.csv plus utterance lists in
data/<dataset>/subsets/, which the evaluators select with --utt_list FILE --tag NAME. wav.scp, utt2spk, spk2gender and the
audio are not touched; the utterance set and order of labels.csv must stay identical (checked).

Columns written (existing ones of the same name are replaced):
    unit             speaker id for speaker-level scoring; a speaker with sessions under BOTH labels
                     (12 in Saarbruecken) becomes two units <speaker>_L0 / <speaker>_L1. Folds still group by
                     `speaker`, so the two sessions of one person never end up on both sides of a split.
    in_analysis      1 = part of the main analysis set, 0 = excluded
    exclude_reason   why not (empty when in_analysis = 1)
  Saarbruecken (labels.csv has `age` and `recording`):
    adult            age >= 18 (the 26 child recordings are excluded: adult anonymizer targets)
    matched          1 = in the age x sex matched subset: coarsened exact matching of (speaker, label) units on
                     sex x 5-year age bins, equal numbers per group in every cell, seed 0 (Milestone 1, 3.5)
  TORGO (labels.csv has `mic` and `session`):
    prompt_key       prompt without bracketed notes, terminal escape codes, case and punctuation
    item_kind        instruction (prompt starts with '[': non-speech / DDK / vowel tasks), word (<= 1 token
                     after removing notes, e.g. 'tear [as in ...]'), sentence
    prompt_shared    1 = a sentence read by at least one control AND one dysarthric speaker. The groups read
                     largely different sentences (controls 317, dysarthric 155, 131 shared), so anything that
                     depends on the sentence (length, pauses, transcript) predicts the label by itself.
Subset lists (data/<dataset>/subsets/<name>.txt, one utt per line):
    saarb_*:  analysis (adults), matched (adults, age x sex matched)
    torgo_*:  analysis (read sentences), shared (read sentences on prompts both groups read)

Run from the VPC repo root (login node, seconds):
    python health/data/annotate_labels.py saarb_phrase torgo_sentence            # writes, keeps labels.orig.csv
    python health/data/annotate_labels.py saarb_phrase torgo_sentence --dry_run  # only prints the summary
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
OWN_COLS = ["unit", "in_analysis", "exclude_reason", "adult", "matched", "prompt_key", "item_kind", "prompt_shared"]


def folded_auc(y, x):
    """max(AUC, 1 - AUC): how well x separates the groups, either direction (nan if undefined)."""
    from sklearn.metrics import roc_auc_score
    y, x = np.asarray(y), np.asarray(x, float)
    ok = np.isfinite(x)
    if len(set(y[ok])) < 2:
        return np.nan
    a = roc_auc_score(y[ok], x[ok])
    return max(a, 1 - a)


def prompt_key(p) -> str:
    p = re.sub(r"\x1b?\[[0-9;]*[A-D]", "", str(p) if isinstance(p, str) else "")  # terminal arrow-key codes
    p = re.sub(r"\[[^\]]*\]", "", p)                                               # bracketed notes
    return " ".join(re.sub(r"[^a-z' ]", " ", p.lower()).split())


def item_kind(prompt) -> str:
    p = prompt if isinstance(prompt, str) else ""
    if re.match(r"^\s*\[", p):
        return "instruction"
    return "word" if len(prompt_key(p).split()) <= 1 else "sentence"


def add_units(d):
    n_lab = d.groupby("speaker").label.nunique()
    mixed = d.speaker.map(n_lab).gt(1)
    d["unit"] = np.where(mixed, d.speaker + "_L" + d.label.astype(str), d.speaker)
    return int(mixed.groupby(d.speaker).first().sum())


def saarbruecken(d, sex):
    age = pd.to_numeric(d.age, errors="coerce")
    d["adult"] = (age >= 18).astype(int)
    d["exclude_reason"] = np.where(age.isna(), "age_unknown", np.where(age < 18, "under_18", ""))
    d["in_analysis"] = (d.exclude_reason == "").astype(int)
    a = d[d.in_analysis == 1].assign(sex=lambda x: x.speaker.map(sex), age_num=age)
    if a.sex.isna().any():
        sys.exit("speakers without spk2gender entry: " + ", ".join(a[a.sex.isna()].speaker.unique()[:5]))
    u = a.groupby(["speaker", "label"]).agg(sex=("sex", "first"), age=("age_num", "mean")).reset_index()
    u["cell"] = u.sex + "_" + (u.age // 5 * 5).astype(int).astype(str)
    keep = []
    for _, g in u.groupby("cell"):
        k = min((g.label == 1).sum(), (g.label == 0).sum())
        for lab in (0, 1):
            gg = g[g.label == lab]
            keep += list(gg.sample(k, random_state=SEED).index) if k else []
    um = u.loc[keep]
    key = pd.MultiIndex.from_frame(d[["speaker", "label"]])
    d["matched"] = (key.isin(pd.MultiIndex.from_frame(um[["speaker", "label"]])) & (d.in_analysis == 1)).astype(int)
    info = {"units (adults)": len(u), "units (matched)": len(um),
            "age AUC adults": round(folded_auc(u.label, u.age), 3),
            "age AUC matched": round(folded_auc(um.label, um.age), 3),
            "median age pat/ctl, adults": (u[u.label == 1].age.median(), u[u.label == 0].age.median()),
            "median age pat/ctl, matched": (um[um.label == 1].age.median(), um[um.label == 0].age.median())}
    subsets = {"analysis": d.in_analysis == 1, "matched": d.matched == 1}
    return info, subsets


def torgo(d):
    d["prompt_key"] = d.prompt.map(prompt_key)
    d["item_kind"] = d.prompt.map(item_kind)
    d["exclude_reason"] = np.where(d.item_kind == "sentence", "", "not_a_sentence:" + d.item_kind)
    d["in_analysis"] = (d.exclude_reason == "").astype(int)
    s = d[d.in_analysis == 1]
    by_group = s.groupby("prompt_key").label.nunique()
    d["prompt_shared"] = ((d.in_analysis == 1) & d.prompt_key.map(by_group).eq(2)).astype(int)
    ctl, dys = set(s[s.label == 0].prompt_key), set(s[s.label == 1].prompt_key)
    sh = d[d.prompt_shared == 1]
    info = {"item kinds": d.item_kind.value_counts().to_dict(),
            "distinct sentences ctl / dys / shared": (len(ctl), len(dys), len(ctl & dys)),
            "share of sentence utts on shared prompts, ctl / dys":
                tuple(round(float(s[s.label == g].prompt_key.isin(ctl & dys).mean()), 3) for g in (0, 1)),
            "shared subset: utts ctl / dys": (int((sh.label == 0).sum()), int((sh.label == 1).sum())),
            "shared subset: speakers": int(sh.speaker.nunique())}
    if "mic" in d:
        info["array-mic share ctl / dys (analysis)"] = tuple(
            round(float((s[s.label == g].mic == "wav_arrayMic").mean()), 3) for g in (0, 1))
    subsets = {"analysis": d.in_analysis == 1, "shared": d.prompt_shared == 1}
    return info, subsets


def annotate(ds, data_root, dry_run):
    ddir = Path(data_root) / ds
    p = ddir / "labels.csv"
    if not p.exists():
        sys.exit(f"{p} not found")
    raw = pd.read_csv(p, dtype=str, keep_default_na=False)
    d = raw.drop(columns=[c for c in OWN_COLS if c in raw.columns]).copy()
    d["label"] = pd.to_numeric(d.label, errors="coerce")
    bad = d.label.isna() | ~d.label.isin([0, 1])
    if bad.any():
        print(f"WARNING {ds}: {int(bad.sum())} rows without a 0/1 label (kept, in_analysis=0)")
    d["label"] = d.label.fillna(-1).astype(int)
    sex = {}
    if (ddir / "spk2gender").exists():
        sex = dict(l.split() for l in (ddir / "spk2gender").read_text(encoding="utf-8").splitlines() if l.strip())

    n_mixed = add_units(d)
    if {"age", "recording"} <= set(d.columns):
        kind, (info, subsets) = "saarbruecken", saarbruecken(d, sex)
    elif {"mic", "session"} <= set(d.columns):
        kind, (info, subsets) = "torgo", torgo(d)
    else:
        kind = "generic"
        d["in_analysis"], d["exclude_reason"] = 1, ""
        info, subsets = {}, {"analysis": d.in_analysis == 1}
    d.loc[bad, "in_analysis"] = 0
    d.loc[bad, "exclude_reason"] = "no_label"
    for k in subsets:
        subsets[k] = subsets[k] & ~bad

    # the utterance set and order must not change: anonymized outputs are keyed by these ids
    assert list(d.utt) == list(raw.utt), "utterance ids changed"
    d["label"] = raw.label  # write the label exactly as it was

    print(f"\n== {ds} ({kind}): {len(d)} utts, {d.speaker.nunique()} speakers, "
          f"{n_mixed} speakers with both labels -> split into units")
    for k, v in info.items():
        print(f"   {k}: {v}")
    for name, m in subsets.items():
        sub = d[m]
        print(f"   subset {name:9s}: {len(sub)} utts, {sub.unit.nunique()} units "
              f"(label 1: {sub[sub.label.astype(str) == '1'].unit.nunique()}, "
              f"label 0: {sub[sub.label.astype(str) == '0'].unit.nunique()})")
    reasons = d[d.in_analysis == 0].exclude_reason.value_counts()
    if len(reasons):
        print("   excluded:", reasons.to_dict())
    if dry_run:
        print("   (dry run: nothing written)")
        return
    backup = ddir / "labels.orig.csv"
    if not backup.exists():
        shutil.copy2(p, backup)
    tmp = p.with_suffix(".tmp")
    d.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(p)
    (ddir / "subsets").mkdir(exist_ok=True)
    for name, m in subsets.items():
        with open(ddir / "subsets" / f"{name}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(f"{u}\n" for u in sorted(d.utt[m]))
    print(f"   wrote {p} (original kept as {backup.name}) and subsets/{{{','.join(subsets)}}}.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    for ds in args.datasets:
        annotate(ds, args.data_root, args.dry_run)


if __name__ == "__main__":
    main()
