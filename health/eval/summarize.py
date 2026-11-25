#!/usr/bin/env python3
"""Collect the five evaluators into one privacy-utility table per (dataset, system).

Reads whatever exists under exp/health_eval/ (missing evaluators just leave empty columns) and writes
exp/health_eval/summary.csv and summary.md. Columns:
    check_status                     evaluator 5 (OK / WARN / FAIL)
    eer_OA, eer_AA, eer_SI           evaluator 1 (%; OO is on the 'orig' row); SI = semi-informed back-end,
                                     on speaker-disjoint within-fold trials only (orig row: same back-end on
                                     original speech); privacy_utility.py has the CIs;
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

    python health/eval/summarize.py
"""
import numpy as np
import pandas as pd

from common import EXP, ORIG, write_csv

PRAAT_KEY = ["f0_mean_hz", "f0_sd_st", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "cpps_db",
             "f1_hz", "f2_hz", "speech_rate", "articulation_rate", "pause_ratio"]


def read_all(sub, name):
    fs = sorted((EXP / sub).glob(f"*/{name}"))
    fs = [f for f in fs if not f.parent.name.startswith("_")]
    return pd.concat([pd.read_csv(f).assign(_dir=f.parent.name) for f in fs], ignore_index=True) if fs else None


def main():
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
        raise SystemExit(f"nothing under {EXP} yet")
    out = pd.concat(parts, axis=1).reset_index()
    out["_o"] = out.system != ORIG
    out = out.sort_values(["dataset", "_o", "system"]).drop(columns="_o")
    write_csv(out, EXP / "summary.csv")
    try:
        md = out.round(3).to_markdown(index=False)
    except ImportError:  # tabulate not installed
        md = out.round(3).to_string(index=False)
    (EXP / "summary.md").write_text(md + "\n", encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
