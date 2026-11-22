#!/usr/bin/env python3
"""Evaluator 6: content utility where there are no words. Is a sustained vowel still the same vowel?

WER cannot be computed for sustained vowels, so this measures whether vowel identity (/a/ /i/ /u/ ...)
survives anonymization. Datasets without vowel items are skipped.

Vowel label per utterance: labels.csv column `vowel`, else taken from the item code or file name:
Saarbruecken <id>-a_n.nsp, Italian PVS item VA1..VU2, NeuroVoz material A1..U3.

Features
    formants        F1, F2, F3 (Praat; from eval_markers.py's cache, computed if missing)
    formants_norm   F1-F3 z-scored within each recording session (Lobanov 1971), or within the speaker
                    when there is no `recording` column: removes vocal-tract size, which anonymizers change
                    on purpose, and keeps the vowel's position relative to the speaker's other vowels.
                    Needs >= 2 different vowels per session.
    wavlm           WavLM-Large mean-pooled (feature cache shared with eval_diagnosis.py), --wavlm_layer
Classifier: standardizer -> multinomial logistic regression (C = --C), speaker-grouped stratified K-fold
(folds drawn from the original speakers and reused for every system, so comparisons are paired),
repeated over --seeds.
Conditions
    orig        train original   -> test original   (reference)
    mismatched  train original   -> test anonymized (does the anonymized vowel still match real speech?)
    matched     train anonymized -> test anonymized (are the vowels still distinct at all?)
Metrics: accuracy (chance = 1 / number of vowels) and macro-F1, over all speakers and per diagnosis group,
with a 95 % speaker-bootstrap CI (stratified by label) and the paired CI of the accuracy change vs orig.

Writes exp/health_eval/vowel/<dataset>/{predictions.csv, summary.csv}.

    python health/eval/eval_vowel.py saarb_vowel
    python health/eval/eval_vowel.py saarb_vowel --features formants formants_norm
"""
import argparse
import re
import warnings

import numpy as np
import pandas as pd

from common import (EXP, ORIG, add_common_args, discover_systems, draws_ci, enter_repo, load_labels, log, original,
                    ratio_draws, restrict_utts, result_name, speaker_draws, unit_of, write_csv)

FEATURES = ["formants", "formants_norm", "wavlm"]
VOWEL_TASKS = {"vowel", "vowels", "sustained"}
SAARB = re.compile(r"-([aeiou])_(?:n|l|h|lhl)\.\w+$", re.I)
IPVS = re.compile(r"^V([AEIOU])\d*$", re.I)
NEUROVOZ = re.compile(r"^([AEIOU])\d*$", re.I)


def vowel_of(row):
    v = (row.get("vowel") or "").strip().lower()
    if v:
        return v
    for col, rx in (("item", IPVS), ("material", NEUROVOZ)):
        m = rx.match((row.get(col) or "").strip())
        if m:
            return m.group(1).lower()
    m = SAARB.search(row.get("source") or "")
    return m.group(1).lower() if m else None


def formants(d, utts, labels, args):
    """DataFrame [utt x f1_hz f2_hz f3_hz] from eval_markers.py's Praat cache (computed where missing)."""
    # always through measure(): it reuses the cache but recomputes rows whose audio changed since then
    from eval_markers import measure
    want = [u for u in utts if u in d.wav]
    have = measure(d, want, labels, args.jobs, False)
    return have.reindex(want)[["f1_hz", "f2_hz", "f3_hz"]]


def lobanov(t, labels):
    """z-score each formant within the recording session (or speaker)."""
    key = "recording" if all(labels[u].get("recording") for u in t.index) else "speaker"
    grp = pd.Series({u: labels[u][key] or labels[u]["speaker"] for u in t.index})
    vow = pd.Series({u: labels[u]["_vowel"] for u in t.index})
    g = t.groupby(grp)
    z = (t - g.transform("mean")) / g.transform("std")
    z.loc[(grp.map(vow.groupby(grp).nunique()) < 2).reindex(z.index).to_numpy()] = np.nan
    return z


def feature_table(kind, d, utts, labels, args):
    if kind in ("formants", "formants_norm"):
        t = formants(d, utts, labels, args)
        if kind == "formants_norm":
            t = lobanov(t, labels)
        t = t[np.isfinite(t.to_numpy()).all(axis=1)]
        return list(t.index), t.to_numpy(float)
    import features
    u, X = features.wavlm(d, utts, ckpt=args.wavlm_ckpt, device=args.device)
    if not len(u):
        return [], np.zeros((0, 0))
    X = X[:, 1:].mean(1) if args.wavlm_layer == "avg" else X[:, int(args.wavlm_layer)]
    return list(u), X.astype(float)


def make_model(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def speaker_folds(spk, y, n_folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    m = {}
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                                .split(spk, y, groups=spk)):
        for s in set(spk[te]):
            m[s] = k
    return m


def acc_draws(correct, spk, pos, W):
    """Mean of `correct` (per item, averaged over seeds) under every speaker resample."""
    return ratio_draws(correct, np.ones(len(correct)), spk, pos, W)


def summarize(pred, labels, n_boot):
    from sklearn.metrics import f1_score
    # bootstrap per scoring unit (as the other evaluators): a person recorded under both labels would
    # otherwise sit in one label stratum while half of their items are in the other label's group
    pred = pred.assign(speaker=[unit_of(labels, u) for u in pred.utt])
    spks, W = speaker_draws({unit_of(labels, u): labels[u]["label"] for u in pred.utt.unique()}, n_boot)
    pos = {s: i for i, s in enumerate(spks)}
    # per utterance: fraction of seeds that got it right
    per_utt = (pred.assign(correct=(pred.pred == pred.vowel).astype(float))
               .groupby(["feature", "system", "condition", "utt"])
               .agg(correct=("correct", "mean"), speaker=("speaker", "first"), label=("label", "first"))
               .reset_index())
    rows = []
    for (feat, sysname, cond), g in per_utt.groupby(["feature", "system", "condition"]):
        p = pred[(pred.feature == feat) & (pred.system == sysname) & (pred.condition == cond)]
        f1 = p.groupby("seed").apply(lambda s: f1_score(s.vowel, s.pred, average="macro")).mean()
        ref = per_utt[(per_utt.feature == feat) & (per_utt.system == ORIG)].set_index("utt").correct
        for grp, m in [("all", np.ones(len(g), bool)), ("label0", (g.label == 0).to_numpy()),
                       ("label1", (g.label == 1).to_numpy())]:
            gg = g[m]
            if not len(gg):
                continue
            r = dict(feature=feat, system=sysname, condition=cond, group=grp, n_utts=len(gg),
                     n_spk=gg.speaker.nunique(), n_vowels=p.vowel.nunique(), accuracy=float(gg.correct.mean()),
                     macro_f1=float(f1) if grp == "all" else np.nan)
            r["acc_ci_lo"], r["acc_ci_hi"] = draws_ci(acc_draws(gg.correct.to_numpy(), gg.speaker, pos, W))
            if sysname != ORIG and len(ref):
                both = gg[gg.utt.isin(ref.index)]
                diff = both.correct.to_numpy() - ref.loc[both.utt].to_numpy()
                r["delta_acc"] = float(diff.mean())
                r["delta_ci_lo"], r["delta_ci_hi"] = draws_ci(acc_draws(diff, both.speaker, pos, W))
            rows.append(r)
    return pd.DataFrame(rows)


def run_dataset(ds, args):
    labels = load_labels(ds)
    orig = original(ds)
    utts = [u for u in orig.wav if u in labels and (labels[u].get("task") or "").lower() in VOWEL_TASKS]
    if not utts:
        log(f"{ds}: no sustained-vowel items; skipped")
        return
    for u in utts:
        labels[u]["_vowel"] = vowel_of(labels[u])
    no_v = [u for u in utts if not labels[u]["_vowel"]]
    if no_v:
        log(f"{ds}: {len(no_v)} vowel items without a vowel label (e.g. {no_v[0]}) are ignored")
    utts = [u for u in utts if labels[u]["_vowel"]]
    if utts and args.utt_list:
        utts = restrict_utts(ds, utts, args)
        if not utts:
            return
    vowels = sorted({labels[u]["_vowel"] for u in utts})
    if len(vowels) < 2:
        log(f"{ds}: only one vowel ({vowels}); nothing to classify")
        return
    systems = discover_systems(ds, args.systems, args.exclude)
    log(f"{ds}: {len(utts)} vowel items, vowels {vowels}, systems: {', '.join(systems) or 'none'}")

    preds = []
    for feat in args.features:
        tabs = {}
        for name, d in [(ORIG, orig)] + list(systems.items()):
            u, X = feature_table(feat, d, utts, labels, args)
            tabs[name] = (np.array(u), X)
            log(f"  {feat}/{name}: {len(u)} of {len(utts)} items have features")
        u0, _ = tabs[ORIG]
        if not len(u0):
            log(f"  {feat}: no features for the original data; skipped")
            continue
        spk0 = np.array([labels[u]["speaker"] for u in u0])
        y0 = np.array([labels[u]["_vowel"] for u in u0])
        for seed in range(args.seeds):
            fold = speaker_folds(spk0, y0, args.folds, seed)
            for k in range(max(fold.values()) + 1):
                def part(name):
                    u, X = tabs[name]
                    spk = np.array([labels[x]["speaker"] for x in u])
                    y = np.array([labels[x]["_vowel"] for x in u])
                    f = np.array([fold.get(s, -1) for s in spk])
                    return u, X, y, spk, (f != k) & (f >= 0), f == k

                def fit(name):
                    u, X, y, _, tr, _ = part(name)
                    if len(set(y[tr])) < 2:
                        return None
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        return make_model(args.C).fit(X[tr], y[tr])

                def record(name, cond, model):
                    u, X, y, spk, _, te = part(name)
                    if model is None or not te.any():
                        return
                    preds.append(pd.DataFrame({"feature": feat, "system": name, "condition": cond, "seed": seed,
                                               "fold": k, "utt": u[te], "speaker": spk[te],
                                               "label": [labels[x]["label"] for x in u[te]],
                                               "vowel": y[te], "pred": model.predict(X[te])}))
                m0 = fit(ORIG)
                record(ORIG, "orig", m0)
                for name in systems:
                    if len(tabs[name][0]):
                        record(name, "mismatched", m0)
                        record(name, "matched", fit(name))
    if not preds:
        log(f"{ds}: no predictions")
        return
    pred = pd.concat(preds, ignore_index=True)
    out = EXP / "vowel" / result_name(ds, args)
    write_csv(pred, out / "predictions.csv")
    summ = summarize(pred, labels, args.n_boot)
    summ.insert(0, "dataset", result_name(ds, args))
    write_csv(summ, out / "summary.csv")
    s = summ[summ.group == "all"]
    with pd.option_context("display.width", 250):
        print(f"\n{ds}: vowel identity accuracy (chance {1 / len(vowels):.2f})")
        print(s.pivot_table(index="system", columns=["feature", "condition"], values="accuracy").round(3).to_string())
        print()


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--wavlm_layer", default="avg", help="'avg' or a layer index (0 = CNN output)")
    ap.add_argument("--wavlm_ckpt", default=None, help="default: exp/asv_ssl/WavLM-Large.pt")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=8, help="Praat workers if formants must be computed")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    enter_repo()
    import features
    args.wavlm_ckpt = args.wavlm_ckpt or features.DEFAULT_WAVLM
    if args.device is None:
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    for ds in args.datasets:
        run_dataset(ds, args)


if __name__ == "__main__":
    main()
