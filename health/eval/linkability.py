#!/usr/bin/env python3
"""Linkability metrics from saved ASV trial scores: EER (check against results.csv), min Cllr, D<->sys.

Reads exp/health_eval/asv/_linkability/<run>/scores/<system>_<scenario>.csv, written by
    eval_asv.py ... --save_scores --utt_list <all utts> --tag linkall
(health/eval/linkability.sbatch moves those run dirs under _linkability/ so tables.py does not list them
as datasets). Writes exp/health_eval/asv/_linkability/linkability.{csv,md}.

    min Cllr   Cllr after the optimal monotone (PAV) calibration of the scores, in bits; 1 = scores carry no
               speaker information, 0 = perfect. Discrimination only (calibration loss removed).
    Dsys       global linkability D<->sys of Gomez-Barrero et al. (2017), as used by Maouche et al. (2020) for
               voice anonymization: 0 = mated and non-mated scores indistinguishable, 1 = fully linkable.
               Histogram estimate, omega = 1 (equal priors), 100 bins.
For SI the score column is the adapted back-end score (score_cos, plain cosine on the same trials, is ignored).

    python health/eval/linkability.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, write_csv  # noqa: E402

ROOT = EXP / "asv" / "_linkability"


def eer(pos, neg):
    s = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    fnr = 1 - tp / len(pos); fpr = fp / len(neg)
    i = np.argmin(np.abs(fnr - fpr))
    return 100 * (fnr[i] + fpr[i]) / 2


def min_cllr(pos, neg):
    from sklearn.isotonic import IsotonicRegression
    s = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    p = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit_transform(s, y)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    llr = np.log(p / (1 - p)) - np.log(len(pos) / len(neg))  # posterior -> LLR (remove the empirical prior)
    lp, ln = llr[y == 1], llr[y == 0]
    c = 0.5 * (np.mean(np.logaddexp(0, -lp)) + np.mean(np.logaddexp(0, ln))) / np.log(2)
    return float(min(c, 1.0))


def dsys(pos, neg, omega=1.0, n_bins=100):
    lo, hi = min(pos.min(), neg.min()), max(pos.max(), neg.max())
    if hi <= lo:  # every score equal: mated and non-mated cannot be told apart
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    w = edges[1] - edges[0]
    y1 = np.histogram(pos, bins=edges, density=True)[0]
    y2 = np.histogram(neg, bins=edges, density=True)[0]
    lr = np.divide(y1, y2, out=np.ones_like(y1), where=y2 != 0)
    d = 2 * (omega * lr / (1 + omega * lr)) - 1
    d[omega * lr <= 1] = 0
    d[y2 == 0] = 1
    return float(np.sum(w * d * y1))


def main():
    rows = []
    for f in sorted(ROOT.glob("*/scores/*.csv")):
        run = f.parent.parent.name
        system, scenario = f.stem.rsplit("_", 1)
        t = pd.read_csv(f)
        if "score" not in t or "target" not in t:
            print(f"skip {f}: no score/target column"); continue
        t = t.dropna(subset=["score"])
        tgt = t.target.astype(str).str.lower().isin(["true", "1", "target"])
        pos, neg = t.score[tgt].to_numpy(float), t.score[~tgt].to_numpy(float)
        if len(pos) < 10 or len(neg) < 10:
            continue
        rows.append({"dataset": run.replace("@linkall", ""), "system": system, "scenario": scenario,
                     "n_target": len(pos), "n_nontarget": len(neg), "EER": eer(pos, neg),
                     "min_Cllr": min_cllr(pos, neg), "Dsys": dsys(pos, neg)})
        print(f"{run:40s} {system:42s} {scenario:3s} EER {rows[-1]['EER']:6.2f}  "
              f"minCllr {rows[-1]['min_Cllr']:.3f}  Dsys {rows[-1]['Dsys']:.3f}", flush=True)
    if not rows:
        sys.exit(f"no score files under {ROOT}")
    df = pd.DataFrame(rows)
    write_csv(df, ROOT / "linkability.csv")
    with open(ROOT / "linkability.md", "w", encoding="utf-8") as fh:
        fh.write("# Linkability (all utterances)\n\nEER %, min Cllr (bits, 1 = no information), "
                 "Dsys (0 = unlinkable, 1 = fully linkable). Lower EER / Cllr and higher Dsys = less private.\n")
        for ds, g in df.groupby("dataset"):
            p = g.pivot_table(index="system", columns="scenario", values=["EER", "min_Cllr", "Dsys"])
            p.columns = [f"{m} {s}" for m, s in p.columns]
            fh.write(f"\n## {ds}\n\n" + p.round(3).to_markdown() + "\n")
    print(f"wrote {ROOT / 'linkability.md'}")


if __name__ == "__main__":
    main()
