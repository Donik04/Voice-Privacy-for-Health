#!/usr/bin/env python3
"""Headline table: anonymization (privacy) vs downstream health prediction (utility), with CIs.

One row per (dataset[@subset], system), built from the evaluator outputs under exp/health_eval/:
    Privacy (eval_asv.py, mean enrollment; EER %, 95 % speaker-bootstrap CI)
        eer_OO        original vs original (orig row only): the ASV's identity baseline
        eer_OA/AA/SI  ignorant / lazy-informed / semi-informed attacker
        eer_worst     lowest EER over the attackers that ran (the privacy number to report)
        privacy_valid no when EER_OO >= --max_oo (default 35 %): the corpus/trial design has no identity
                      signal to remove, so no privacy claim can be made on it (e.g. Saarbrücken phrase
                      enrolled from vowels, OO 48.7 %)
    Utility (eval_diagnosis.py, speaker-level health AUROC of the seed-averaged scores, 95 % speaker-bootstrap CI)
        auc_<F>_orig          classifier trained and tested on original speech (orig row)
        auc_<F>_matched       trained and tested on anonymized speech of this system = the clinician's model,
                              the downstream utility
        dauc_<F>              matched - orig, paired CI; utility_kept = yes when its CI includes 0 or lies above
        auc_<F>_mismatched    original model applied to anonymized speech (A1 lazy deployment)
        floor_matched         same for the recording-condition features (trivial_channel): health AUROC that
                              is NOT voice; beats_floor_<F> = yes when the lower CI bound of the health AUROC
                              (orig row: auc_<F>_orig vs floor_orig) is above it
    eer_SI is scored on the speaker-disjoint within-fold trials only (see eval_asv.py), not on all trials
    wer_prompt                intelligibility (eval_wer.py), %
F = --features (default wavlm egemaps). Missing evaluators leave empty cells.

Writes exp/health_eval/privacy_utility.csv and privacy_utility.md.

    python health/eval/privacy_utility.py
    python health/eval/privacy_utility.py --datasets torgo_sentence@main saarb_phrase@main
"""
import argparse

import numpy as np
import pandas as pd

from common import EXP, ORIG, log, write_csv


def read_all(sub, name):
    fs = [f for f in sorted((EXP / sub).glob(f"*/{name}")) if not f.parent.name.startswith("_")]
    return pd.concat([pd.read_csv(f).assign(_dir=f.parent.name) for f in fs], ignore_index=True) if fs else None


def fmt(v, lo=np.nan, hi=np.nan, nd=1):
    if v is None or not np.isfinite(v):
        return ""
    s = f"{v:.{nd}f}"
    if np.isfinite(lo) and np.isfinite(hi):
        s += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", nargs="+", default=["wavlm", "egemaps"])
    ap.add_argument("--floor", default="trivial_channel")
    ap.add_argument("--datasets", nargs="+", default=None, help="only these dataset[@tag] names")
    ap.add_argument("--max_oo", type=float, default=35.0, help="EER_OO at or above this: no privacy claim")
    args = ap.parse_args()

    rows = {}

    def put(ds, sysname, **kw):
        rows.setdefault((ds, sysname), {}).update(kw)

    a = read_all("asv", "results.csv")
    if a is not None:
        a = a[(a.group == "all") & ~a._dir.str.endswith("__concat")]
        # one trial design per dataset: several result dirs (e.g. a stale within-dataset run next to the
        # cross-task __enroll_ run) would otherwise mix their EERs on one row
        keep = []
        for ds, dirs in a.groupby("dataset")._dir.unique().items():
            dirs = list(dirs)
            if len(dirs) > 1:
                pick = [x for x in dirs if "__enroll_" in x] or dirs
                pick = max(pick, key=lambda x: (EXP / "asv" / x / "results.csv").stat().st_mtime)
                log(f"WARNING {ds}: ASV results in {', '.join(sorted(dirs))}; using {pick} "
                    "(cross-task enrollment preferred, as in run_eval.sh, then the newest)")
                dirs = [pick]
            keep += dirs
        a = a[a._dir.isin(keep)]
        for col in ("EER_ci_lo", "EER_ci_hi"):
            if col not in a:
                a[col] = np.nan
        for r in a.itertuples():
            put(r.dataset, r.system, **{f"eer_{r.scenario}": r.EER, f"eer_{r.scenario}_lo": r.EER_ci_lo,
                                        f"eer_{r.scenario}_hi": r.EER_ci_hi})
    d = read_all("diagnosis", "summary.csv")
    if d is not None:
        # point value = AUROC of the seed-averaged scores: the statistic its CI and the paired dAUROC are
        # computed on (auc_spk_mean, the mean of the per-seed AUROCs, can fall outside that CI)
        point = "auc_spk_avgscore" if "auc_spk_avgscore" in d else "auc_spk_mean"
        for r in d.itertuples():
            f = r.feature
            if f not in args.features and f != args.floor:
                continue
            if r.condition == "orig" and r.system == ORIG:
                key = f"auc_{f}_orig" if f != args.floor else "floor_orig"
                put(r.dataset, ORIG, **{key: getattr(r, point), key + "_lo": r.auc_spk_ci_lo,
                                        key + "_hi": r.auc_spk_ci_hi})
            elif r.condition in ("matched", "mismatched") and r.system != ORIG:
                key = f"auc_{f}_{r.condition}" if f != args.floor else f"floor_{r.condition}"
                kw = {key: getattr(r, point), key + "_lo": r.auc_spk_ci_lo, key + "_hi": r.auc_spk_ci_hi}
                if r.condition == "matched" and f != args.floor:
                    kw.update({f"dauc_{f}": r.delta_auc_spk, f"dauc_{f}_lo": r.delta_ci_lo,
                               f"dauc_{f}_hi": r.delta_ci_hi})
                put(r.dataset, r.system, **kw)
    w = read_all("wer", "summary.csv")
    if w is not None:
        w = w[(w.group == "all") & (w.ref_type == "prompt")]
        for r in w.itertuples():
            put(r.dataset, r.system, wer_prompt=r.wer)
    if not rows:
        raise SystemExit(f"nothing under {EXP} yet (run the asv / diagnosis evaluators first)")

    t = pd.DataFrame.from_dict(rows, orient="index")
    t.index = pd.MultiIndex.from_tuples(t.index, names=["dataset", "system"])
    t = t.reset_index()
    if args.datasets:
        t = t[t.dataset.isin(args.datasets)]
    # per-dataset reference values onto every row
    oo = t[t.system == ORIG].set_index("dataset")
    t["eer_OO_ref"] = t.dataset.map(oo["eer_OO"]) if "eer_OO" in oo else np.nan
    t["privacy_valid"] = np.where(t.eer_OO_ref.isna(), "", np.where(t.eer_OO_ref < args.max_oo, "yes", "no"))
    att = [c for c in ("eer_OA", "eer_AA", "eer_SI") if c in t]
    if att:
        t["eer_worst"] = t[att].min(axis=1, skipna=True)
        has = t[att].notna().any(axis=1)
        t["worst_attacker"] = pd.Series(None, index=t.index, dtype=object)
        if has.any():
            t.loc[has, "worst_attacker"] = t.loc[has, att].idxmin(axis=1).str[4:]
        t.loc[t.system == ORIG, ["eer_worst", "worst_attacker"]] = np.nan
    for f in args.features:
        if f"dauc_{f}" in t:
            hi = t[f"dauc_{f}_hi"]  # kept: the CI of matched - orig includes 0 or lies above it
            t[f"utility_kept_{f}"] = np.where(t[f"dauc_{f}"].isna(), "",
                                              np.where(hi.isna(), "?", np.where(hi >= 0, "yes", "no")))
    for f in args.features:
        # beats_floor: the lower CI bound of the health AUROC is above the recording-condition AUROC
        # (orig row: trained/tested on original speech; other rows: matched)
        nan = pd.Series(np.nan, index=t.index)
        lo = t.get(f"auc_{f}_matched_lo", nan).where(t.system != ORIG, t.get(f"auc_{f}_orig_lo", nan))
        fl = t.get("floor_matched", nan).where(t.system != ORIG, t.get("floor_orig", nan))
        if lo.notna().any() and fl.notna().any():
            t[f"beats_floor_{f}"] = np.where(lo.isna() | fl.isna(), "", np.where(lo > fl, "yes", "no"))
    t["_o"] = t.system != ORIG
    t = t.sort_values(["dataset", "_o", "system"]).drop(columns="_o")
    write_csv(t, EXP / "privacy_utility.csv")

    # readable table: value [CI]
    md = []
    for ds, g in t.groupby("dataset", sort=False):
        valid = g.privacy_valid.iloc[0] if "privacy_valid" in g else ""
        md.append(f"## {ds}\n")
        if valid == "no":
            md.append(f"Privacy not assessable: EER_OO = {g.eer_OO_ref.iloc[0]:.1f} % >= {args.max_oo:.0f} % "
                      "(the ASV cannot identify the original speakers in this trial design).\n")
        out = pd.DataFrame({"system": g.system})
        for s in ("OO", "OA", "AA", "SI"):
            c = f"eer_{s}"
            if c in g:
                out[f"EER {s} %"] = [fmt(v, l, h) for v, l, h in zip(g[c], g[c + "_lo"], g[c + "_hi"])]
        if "eer_worst" in g:
            out["EER worst"] = [fmt(v) + (f" ({a})" if isinstance(a, str) else "")
                                for v, a in zip(g.eer_worst, g.worst_attacker)]
        for f in args.features:
            if f"auc_{f}_matched" in g or f"auc_{f}_orig" in g:
                v = g.get(f"auc_{f}_matched", pd.Series(np.nan, index=g.index)).fillna(
                    g.get(f"auc_{f}_orig", pd.Series(np.nan, index=g.index)))
                lo = g.get(f"auc_{f}_matched_lo", pd.Series(np.nan, index=g.index)).fillna(
                    g.get(f"auc_{f}_orig_lo", pd.Series(np.nan, index=g.index)))
                hi = g.get(f"auc_{f}_matched_hi", pd.Series(np.nan, index=g.index)).fillna(
                    g.get(f"auc_{f}_orig_hi", pd.Series(np.nan, index=g.index)))
                out[f"AUROC {f}"] = [fmt(*x, nd=2) for x in zip(v, lo, hi)]
            if f"dauc_{f}" in g:
                out[f"dAUROC {f}"] = [fmt(*x, nd=2) for x in zip(g[f"dauc_{f}"], g[f"dauc_{f}_lo"],
                                                                  g[f"dauc_{f}_hi"])]
            if f"auc_{f}_mismatched" in g:
                out[f"AUROC {f} lazy"] = [fmt(v, nd=2) for v in g[f"auc_{f}_mismatched"]]
        if "floor_matched" in g or "floor_orig" in g:
            out["floor AUROC"] = [fmt(v, nd=2) for v in g.get("floor_matched", pd.Series(np.nan, index=g.index))
                                  .fillna(g.get("floor_orig", pd.Series(np.nan, index=g.index)))]
        if "wer_prompt" in g:
            out["WER %"] = [fmt(v) for v in g.wer_prompt]
        try:
            md.append(out.to_markdown(index=False))
        except ImportError:
            md.append(out.to_string(index=False))
        md.append("")
    md.append("AUROC: speaker-level health AUROC; orig row = trained/tested on original speech, other rows = "
              "trained/tested on that system's output (matched). dAUROC = matched - orig (paired). "
              "lazy = original model on anonymized speech. floor = recording-condition features only. "
              "EER worst = lowest EER over the attackers that ran.")
    (EXP / "privacy_utility.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
