#!/usr/bin/env python3
"""The result tables of the health evaluation, built from the evaluator outputs under exp/health_eval/.

run_eval.sh calls this as its last step. Every evaluator is optional: a missing one leaves empty cells.
Writes three outputs to exp/health_eval/:

summary.csv, summary.md: every metric, one row per (dataset, system). Columns:
    check_status                     evaluator 5 (OK / WARN / FAIL)
    eer_OA, eer_AA, eer_SI           evaluator 1 (%; OO is on the 'orig' row); SI = semi-informed back-end,
                                     on speaker-disjoint within-fold trials only (orig row: same back-end on
                                     original speech); privacy_utility.csv has the CIs;
                                     eer_<scen>_concat with concatenated enrollment (eval_asv.py --enroll_mode concat)
    auc_<feat>_<cond>                evaluator 2, speaker-level AUC, mean over seeds
    dauc_<feat>_matched              matched AUC - original AUC (paired, seed-averaged scores)
    hlr_<feat>_<cond>                health-leakage ratio (AUC_anon - .5) / (AUC_orig - .5), where AUC_orig >= 0.70
                                     (<feat>: egemaps wavlm trivial ... text; <cond>: mismatched matched pooled pooled_loo)
    gain_<feat>_over_channel         AUC(feat) - AUC(trivial_channel), condition orig on the orig row, matched
                                     otherwise (contrasts.csv has the CIs and the other pairs)
    marker_ccc_median                evaluator 3, median utterance-level CCC over the Praat markers
    marker_n_effect                  Praat markers with a baseline group effect (|g_orig| >= 0.5, CI excl. 0)
    marker_retention_median          median g_anon / g_orig over those markers
    marker_frac_kept, _lost          share of those markers whose effect survives (CI of g_anon excludes 0, same
                                     sign) / is lost or reversed
    wer_prompt, wer_asr_orig         evaluator 4 (%), all speakers; delta_wer_prompt = WER - WER(orig), same utts
    word_acc                         single-word references (% exactly recognised)
    vowel_acc_<feat>_<cond>          evaluator 6, sustained-vowel identity accuracy

privacy_utility.csv, privacy_utility.md: the headline table, privacy vs downstream health prediction with
95 % CIs, one row per (dataset[@subset], system):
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

report.html: one self-contained page with every result table, per dataset. No server, no internet: open it
in any browser, click a column header to sort. Copy it to a laptop with
    scp <user>@<cluster>:<repo>/exp/health_eval/report.html .

    python health/eval/tables.py
    python health/eval/tables.py --only privacy_utility --datasets torgo_sentence@main saarb_phrase@main
"""
import argparse
import html
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXP, ORIG, log, write_csv

TABLES = ("summary", "privacy_utility", "report")
OUTPUTS = {"summary": ["summary.csv", "summary.md"],
           "privacy_utility": ["privacy_utility.csv", "privacy_utility.md"],
           "report": ["report.html"]}
PRAAT_KEY = ["f0_mean_hz", "f0_sd_st", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "cpps_db",
             "f1_hz", "f2_hz", "speech_rate", "articulation_rate", "pause_ratio"]


def read_all(sub, name):
    """Every exp/health_eval/<sub>/<dir>/<name> as one frame with a _dir column (dirs starting with _ skipped)."""
    fs = [f for f in sorted((EXP / sub).glob(f"*/{name}")) if not f.parent.name.startswith("_")]
    return pd.concat([pd.read_csv(f).assign(_dir=f.parent.name) for f in fs], ignore_index=True) if fs else None


def markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        return df.to_string(index=False)


def fmt(v, lo=np.nan, hi=np.nan, nd=1):
    if v is None or not np.isfinite(v):
        return ""
    s = f"{v:.{nd}f}"
    if np.isfinite(lo) and np.isfinite(hi):
        s += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return s


# ----------------------------------------------------------------------------- summary.csv / .md
def summary():
    parts = []
    c = read_all("checks", "summary.csv")
    if c is not None:
        cols = ["status"] + (["voice_mapping"] if "voice_mapping" in c else [])
        parts.append(c.assign(dataset=c._dir).set_index(["dataset", "system"])[cols]
                     .rename(columns={"status": "check_status"}))
    a = read_all("asv", "results.csv")
    if a is not None:
        a = a[a.group == "all"].copy()
        a["dataset"] = a._dir.str.split("__").str[0]
        a["scen"] = "eer_" + a.scenario + np.where(a._dir.str.endswith("__concat"), "_concat", "")
        parts.append(a.pivot_table(index=["dataset", "system"], columns="scen", values="EER"))
    d = read_all("diagnosis", "summary.csv")
    if d is not None:
        p = d.pivot_table(index=["dataset", "system"], columns=["feature", "condition"], values="auc_spk_mean")
        p.columns = [f"auc_{f}_{c}" for f, c in p.columns]
        parts.append(p)
        m = d[d.condition == "matched"].pivot_table(index=["dataset", "system"], columns="feature",
                                                    values="delta_auc_spk")
        parts.append(m.rename(columns=lambda f: f"dauc_{f}_matched"))
        if "hlr" in d and d.hlr.notna().any():
            h = d[d.condition != ORIG].pivot_table(index=["dataset", "system"], columns=["feature", "condition"],
                                                   values="hlr")
            h.columns = [f"hlr_{f}_{c}" for f, c in h.columns]
            parts.append(h)
    c = read_all("diagnosis", "contrasts.csv")
    if c is not None:
        c = c[(c.feature_b == "trivial_channel")
              & (((c.system == ORIG) & (c.condition == "orig")) | ((c.system != ORIG) & (c.condition == "matched")))]
        if len(c):
            p = c.pivot_table(index=["dataset", "system"], columns="feature_a", values="delta")
            parts.append(p.rename(columns=lambda f: f"gain_{f}_over_channel"))
    k = read_all("markers", "agreement.csv")
    if k is not None:
        k = k[k.marker.isin(PRAAT_KEY)]
        g = k.groupby(["dataset", "system"])
        mk = pd.DataFrame({"marker_ccc_median": g.ccc_utt.median()})
        if "effect_ok" in k:  # agreement.csv with bootstrap CIs
            eff = k[k.effect_ok.astype(str).str.lower() == "true"]
            ge = eff.groupby(["dataset", "system"])
            mk["marker_n_effect"] = ge.size()
            mk["marker_retention_median"] = ge.retention.median()
            mk["marker_frac_kept"] = ge.retention_class.apply(
                lambda s: s.isin(["retained", "amplified", "attenuated"]).mean())
            mk["marker_frac_lost"] = ge.retention_class.apply(lambda s: s.isin(["lost", "reversed"]).mean())
        else:
            strong = k[k.g_orig.abs() >= 0.5]
            mk["marker_retention_median"] = strong.groupby(["dataset", "system"]).retention.median()
        parts.append(mk)
    w = read_all("wer", "summary.csv")
    if w is not None:
        w = w[w.group == "all"]
        p = w.pivot_table(index=["dataset", "system"], columns="ref_type", values="wer")
        parts.append(p.rename(columns=lambda r: f"wer_{r}"))
        if "delta_wer" in w:
            p = w[w.ref_type == "prompt"].pivot_table(index=["dataset", "system"], values="delta_wer")
            parts.append(p.rename(columns={"delta_wer": "delta_wer_prompt"}))
        if "word_acc" in w and w.word_acc.notna().any():
            parts.append(w[w.ref_type == "prompt"].pivot_table(index=["dataset", "system"], values="word_acc"))
    v = read_all("vowel", "summary.csv")
    if v is not None:
        v = v[v.group == "all"]
        p = v.pivot_table(index=["dataset", "system"], columns=["feature", "condition"], values="accuracy")
        p.columns = [f"vowel_acc_{f}_{c}" for f, c in p.columns]
        parts.append(p)
    if not parts:
        return print(f"summary: nothing under {EXP} yet")
    out = pd.concat(parts, axis=1).reset_index()
    out["_o"] = out.system != ORIG
    out = out.sort_values(["dataset", "_o", "system"]).drop(columns="_o")
    write_csv(out, EXP / "summary.csv")
    (EXP / "summary.md").write_text(markdown(out.round(3)) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.round(3).to_string(index=False))



# ----------------------------------------------------------------------------- privacy_utility.csv / .md
def privacy_utility(args):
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
        return print("privacy_utility: no asv / diagnosis results yet")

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
        md.append(markdown(out))
        md.append("")
    md.append("AUROC: speaker-level health AUROC; orig row = trained/tested on original speech, other rows = "
              "trained/tested on that system's output (matched). dAUROC = matched - orig (paired). "
              "lazy = original model on anonymized speech. floor = recording-condition features only. "
              "EER worst = lowest EER over the attackers that ran.")
    (EXP / "privacy_utility.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))



# ----------------------------------------------------------------------------- report.html
ALIASES = {"asrbn_hifigan_bn_tdnnf_wav2vec2_vq_48_v1": "B5", "sttts": "B3"}

# (evaluator dir, file, title, what the columns mean)
SECTIONS = [
    ("checks", "summary.csv", "5 · Output checks",
     "Sanity of each anonymized copy: missing / silent / clipped / unreadable files, duration ratio. "
     "status OK / WARN / FAIL; notes says why."),
    ("checks", "problems.csv", "5 · Flagged utterances", "The individual utterances behind a WARN / FAIL."),
    ("asv", "results.csv", "1 · Speaker verification (privacy)",
     "EER % of an ECAPA attacker. OO = original vs original (baseline), OA = anonymized trials vs original "
     "enrollment (ignorant attacker), AA = both anonymized (lazy-informed), SI = both anonymized, semi-informed "
     "(back-end adapted on anonymized speech of other speakers; scored only on speaker-disjoint within-fold "
     "trials, so its n_target / n_nontarget are smaller; the orig row's SI is the same back-end on original "
     "speech). EER_cos_same_trials = plain cosine on the SI trials (SI minus it = what the adaptation adds). "
     "EER_ci_lo/hi = 95 % speaker-bootstrap CI. trials_dropped = trials of the design with a missing "
     "embedding. Higher = more private; 50 = chance."),
    ("diagnosis", "summary.csv", "2 · Diagnosis classifier (health utility / leakage)",
     "Speaker-level AUC of a patient-vs-control classifier. auc_spk_mean close to the orig row = health "
     "information kept. delta_auc_spk = AUC_anon - AUC_orig (matched). hlr = (AUC_anon-.5)/(AUC_orig-.5): "
     "1 = all health information kept, 0 = none. Conditions: mismatched (train orig, test anon), matched "
     "(train+test anon), pooled / pooled_loo (attacker trained on all systems)."),
    ("diagnosis", "contrasts.csv", "2 · Leakage beyond recording conditions",
     "delta = AUC(feature_a) - AUC(feature_b) on the same speakers, paired speaker-bootstrap CI. feature_b = "
     "trivial_channel (level, noise floor, clipping, sample rate, non-speech spectrum) or trivial: does a voice "
     "attacker beat the recording-condition floor? X+trivial_channel vs X: what channel adds on top."),
    ("markers", "agreement.csv", "3 · Clinical acoustic markers",
     "Per Praat/openSMILE marker: ccc_utt = utterance-level agreement with the original (1 = identical); "
     "g_orig / g_anon = patient-vs-control effect size before / after; retention = g_anon / g_orig (1 = kept), "
     "interpreted only where effect_ok (|g_orig| >= 0.5, CI excludes 0); delta_g = g_anon - g_orig. *_ci_lo/hi: "
     "95 % speaker-bootstrap CIs. retention_class: retained / attenuated / amplified / lost / reversed / "
     "no_baseline_effect."),
    ("markers", "sweep.csv", "3 · McAdams alpha sweep",
     "Retention per alpha for markers with a baseline effect; slope CI excluding 0 = a real trend; "
     "n_steps_down_sig = drops between neighbouring alphas whose CI excludes 0 (non-monotonic beyond noise)."),
    ("vowel", "summary.csv", "6 · Sustained-vowel identity (content utility without words)",
     "Accuracy of a vowel classifier (/a/ /i/ /u/ ...). formants = raw F1-F3, formants_norm = z-scored within "
     "the session, wavlm = WavLM. mismatched = trained on original speech, matched = trained on anonymized. "
     "delta_acc = change vs original, paired CI."),
    ("wer", "summary.csv", "4 · Intelligibility (WER)",
     "Whisper WER %. ref_type prompt = against the prompt text, asr_orig = against Whisper's transcript of "
     "the original. Lower = more intelligible. group all / label0 (control) / label1 (patient). wer_ci = "
     "speaker-bootstrap CI; delta_wer = WER - WER(orig) on the same utterances; word_acc = single-word items "
     "recognised exactly."),
]

SUMMARY_HELP = {
    "check_status": "output checks: OK / WARN / FAIL",
    "eer_OO": "EER % original vs original (orig row only)",
    "eer_OA": "EER % anonymized vs original enrollment ↑ more private",
    "eer_AA": "EER % anonymized vs anonymized enrollment ↑ more private",
    "eer_SI": "EER % semi-informed attacker (back-end adapted to the anonymizer, within-fold trials; orig row: "
              "same back-end on original speech) ↑ more private",
    "marker_ccc_median": "median agreement of clinical markers with the original ↑ (1 = identical)",
    "eer_OO_concat": "EER % original vs original, enrollment audio concatenated",
    "eer_OA_concat": "EER % OA with concatenated enrollment ↑ more private",
    "eer_AA_concat": "EER % AA with concatenated enrollment ↑ more private",
    "marker_n_effect": "markers with a patient-vs-control effect on the original audio",
    "marker_retention_median": "median patient-vs-control effect kept, over those markers ↑ (1 = kept)",
    "marker_frac_kept": "share of those markers whose effect survives ↑",
    "marker_frac_lost": "share of those markers whose effect is lost or reversed ↓",
    "delta_wer_prompt": "WER increase vs the original audio ↓",
    "word_acc": "% single words recognised exactly ↑",
    "wer_prompt": "WER % vs prompt ↓",
    "wer_asr_orig": "WER % vs Whisper on the original ↓",
}

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6a66;--line:#e3e2de;--head:#f1f0ec;--accent:#2f5d8a;--ok:#2e7d4f;--warn:#a86a00;--fail:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--muted:#9c9a94;--line:#33322f;--head:#21201e;--accent:#8ab4e0;--ok:#6cc08f;--warn:#e0a84a;--fail:#f08a80}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;padding:16px}
main{max-width:1400px;margin:auto}h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 6px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:15px;margin:20px 0 4px}p.help{color:var(--muted);margin:2px 0 8px;max-width:900px}
nav{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:2}
nav a{color:var(--accent);margin-right:14px;text-decoration:none;font-weight:600}
.wrap{overflow-x:auto;max-height:70vh;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);text-align:right}
th{background:var(--head);position:sticky;top:0;cursor:pointer;text-align:center}th:hover{color:var(--accent)}
td:first-child,th:first-child{text-align:left}tr.orig td{font-weight:600}
.OK{color:var(--ok)}.WARN{color:var(--warn)}.FAIL{color:var(--fail)}
input{font:inherit;padding:4px 8px;margin:4px 0;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg)}
details{margin:6px 0}summary{cursor:pointer;color:var(--muted)}
"""

JS = """
document.querySelectorAll('th').forEach(th=>th.addEventListener('click',()=>{
 const t=th.closest('table'),i=[...th.parentNode.children].indexOf(th),b=t.tBodies[0],asc=th.dataset.asc!=='1';
 t.querySelectorAll('th').forEach(h=>delete h.dataset.asc);th.dataset.asc=asc?'1':'0';
 const v=r=>{const s=r.children[i].textContent.trim(),n=parseFloat(s);return isNaN(n)?s:n};
 [...b.rows].sort((x,y)=>{const a=v(x),c=v(y);return (a>c?1:a<c?-1:0)*(asc?1:-1)}).forEach(r=>b.appendChild(r));}));
document.querySelectorAll('input[data-f]').forEach(inp=>inp.addEventListener('input',()=>{
 const q=inp.value.toLowerCase(),t=document.getElementById(inp.dataset.f);
 [...t.tBodies[0].rows].forEach(r=>r.style.display=r.textContent.toLowerCase().includes(q)?'':'none');}));
"""


def table(df, tid):
    df = df.copy()
    if "system" in df:
        df["system"] = df.system.replace(ALIASES)
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].round(3)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cls = ' class="orig"' if r.get("system") == "orig" else ""
        cells = []
        for v in r:
            s = "" if pd.isna(v) else str(v)
            k = f' class="{s}"' if s in ("OK", "WARN", "FAIL") else ""
            cells.append(f"<td{k}>{html.escape(s)}</td>")
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")
    return (f'<input data-f="{tid}" placeholder="filter rows…"><div class="wrap"><table id="{tid}">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")



def report(out):
    summ = pd.read_csv(EXP / "summary.csv") if (EXP / "summary.csv").exists() else None
    dirs = {}
    for ev, fname, *_ in SECTIONS:
        for f in sorted((EXP / ev).glob(f"*/{fname}")):
            if not f.parent.name.startswith("_"):
                dirs.setdefault(f.parent.name.split("__")[0], set()).add(ev)
    datasets = sorted(set(dirs) | (set(summ.dataset) if summ is not None else set()))
    if not datasets:
        return print(f"report: no results under {EXP} yet")

    body, n = [], 0
    for ds in datasets:
        body.append(f'<h2 id="{ds}">{ds}</h2>')
        if summ is not None and (summ.dataset == ds).any():
            s = summ[summ.dataset == ds].drop(columns="dataset").dropna(axis=1, how="all")
            body.append("<h3>Overview (privacy vs utility)</h3>")
            helps = [f"<b>{c}</b>: {SUMMARY_HELP[c]}" for c in s.columns if c in SUMMARY_HELP]
            helps.append("<b>auc_&lt;feat&gt;_&lt;cond&gt;</b>: diagnosis AUC (compare with orig) · "
                         "<b>dauc_*</b>: AUC change vs original (≈0 = kept) · <b>hlr_*</b>: health-leakage ratio (1 = kept) · "
                         "<b>gain_*_over_channel</b>: AUC above the recording-condition attacker (≈0 = no health "
                         "signal beyond channel) · <b>vowel_acc_*</b>: vowel identity accuracy")
            body.append(f'<details><summary>column guide</summary><p class="help">{"<br>".join(helps)}</p></details>')
            n += 1
            body.append(table(s, f"t{n}"))
        for ev, fname, title, help_ in SECTIONS:
            fs = sorted((EXP / ev).glob(f"{ds}/{fname}")) + sorted((EXP / ev).glob(f"{ds}__*/{fname}"))
            for f in fs:
                df = pd.read_csv(f)
                if df.empty:
                    continue
                df = df.drop(columns=[c for c in ("dataset",) if c in df])
                extra = f" ({f.parent.name})" if f.parent.name != ds else ""
                body.append(f"<h3>{title}{html.escape(extra)}</h3><p class='help'>{help_}<br>"
                            f"<code>{html.escape(str(f.relative_to(EXP.parent.parent)))}</code></p>")
                n += 1
                body.append(table(df, f"t{n}"))

    nav = "".join(f'<a href="#{d}">{d}</a>' for d in datasets)
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>Health Eval Results</title>"
            f"<style>{CSS}</style></head><body><main><h1>Health-preserving anonymization: evaluation results</h1>"
            f"<p class='help'>Generated {datetime.now():%Y-%m-%d %H:%M} from {html.escape(str(EXP))}. "
            f"Click a header to sort; type in a filter box to narrow rows (e.g. a system name).</p>"
            f"<nav>{nav}</nav>{''.join(body)}</main><script>{JS}</script></body></html>")
    Path(out).write_text(page, encoding="utf-8")
    print(f"wrote {out}  ({len(datasets)} datasets, {n} tables)")



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=TABLES, default=list(TABLES), help="build only these tables")
    ap.add_argument("--features", nargs="+", default=["wavlm", "egemaps"], help="privacy_utility: AUROC features")
    ap.add_argument("--floor", default="trivial_channel", help="privacy_utility: recording-condition feature")
    ap.add_argument("--datasets", nargs="+", default=None, help="privacy_utility: only these dataset[@tag] names")
    ap.add_argument("--max_oo", type=float, default=35.0, help="privacy_utility: EER_OO at or above this: no privacy claim")
    ap.add_argument("--out", default=str(EXP / "report.html"), help="report: output file")
    args = ap.parse_args()

    failed = []
    for name in args.only:
        # a failed table must not leave an older version behind for eval.sbatch to archive under this job
        for f in OUTPUTS[name]:
            (EXP / f).unlink(missing_ok=True)
        if name == "report" and args.out != str(EXP / "report.html"):
            Path(args.out).unlink(missing_ok=True)
        print(f"\n== {name}")
        try:
            {"summary": summary, "privacy_utility": lambda: privacy_utility(args),
             "report": lambda: report(args.out)}[name]()
        except Exception:
            traceback.print_exc()
            failed.append(name)
    if failed:
        raise SystemExit(f"not written: {', '.join(failed)} (see the errors above)")


if __name__ == "__main__":
    main()
