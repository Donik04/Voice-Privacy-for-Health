#!/usr/bin/env python3
"""Demographic attribute attack: can sex and age still be predicted from anonymized speech?

Speaker-level: each speaker's WavLM-Large features (exp/health_eval/features/<dir>/wavlm_WavLM-Large.npz,
mean of layers 1..24, as eval_diagnosis.py --wavlm_layer avg) are averaged over the speaker's utterances.
Speakers are split into folds (5-fold stratified, or leave-one-speaker-out below 40 speakers), repeated over
--seeds. The folds depend only on the seed and the speakers, so every system that covers the same speakers
is scored on the same folds. Cached features whose audio changed since they were computed (common.stale_cached)
are left out: rerun eval_diagnosis.py to refresh them.
    sex   logistic regression (balanced): balanced accuracy and AUC (sex from data/<ds>/spk2gender)
    age   ridge regression: MAE in years, Pearson r, and MAE of predicting the training mean (chance)
          (age from labels.csv, Saarbruecken only)
Conditions, like the health classifier:
    orig      train and test on original speech (how much the attribute is there at all)
    lazy      train on original, test on the system's output (attacker unaware of the anonymization)
    matched   train and test on the system's output (attacker who anonymizes its own training data)
Writes exp/health_eval/demographics/demographics.{csv,md}.

    python health/eval/demographic_attack.py torgo_sentence torgo_word saarb_vowel saarb_phrase
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, EXP, DataDir, load_labels, spk2gender, stale_cached, write_csv  # noqa: E402

FEAT = "wavlm_WavLM-Large.npz"


def speaker_feats(dirname, utt2spk):
    """Speaker-mean WavLM features of data/<dirname>/ from the eval_diagnosis.py cache, None if not cached."""
    p = EXP / "features" / dirname / FEAT
    if not p.exists() or not (DATA / dirname / "wav.scp").exists():
        return None
    z = np.load(p, allow_pickle=False)
    utts, X = [str(u) for u in z["utts"]], z["X"][:, 1:].mean(1).astype("float64")
    stale = stale_cached(DataDir(DATA / dirname, dirname), p, utts)
    if stale:
        print(f"{dirname}: {len(stale)} cached rows are from older audio, left out (rerun eval_diagnosis.py)")
    df = pd.DataFrame(X, index=utts)
    df = df[df.index.isin(utt2spk.keys()) & ~df.index.isin(stale)]
    return df.groupby(df.index.map(utt2spk)).mean()


def folds(spks, y, n_folds, seed):
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold
    if len(spks) < 40:
        return list(LeaveOneOut().split(spks))
    if y is None:
        from sklearn.model_selection import KFold
        return list(KFold(n_folds, shuffle=True, random_state=seed).split(spks))
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(spks, y))


def run(ds, args):
    from scipy.stats import pearsonr
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = load_labels(ds)
    utt2spk = {u: r["speaker"] for u, r in labels.items()}
    gender = spk2gender(ds)
    age = {}
    if any(r.get("age") not in (None, "") for r in labels.values()):
        a = pd.Series({u: r.get("age") for u, r in labels.items()}, dtype="object")
        a = pd.to_numeric(a, errors="coerce")
        age = a.groupby(a.index.map(utt2spk)).mean().dropna().to_dict()

    orig = speaker_feats(ds, utt2spk)
    if orig is None:
        print(f"{ds}: no original WavLM features, skipped"); return []
    systems = sorted(p.name[len(ds) + 1:] for p in (EXP / "features").glob(f"{ds}_*") if (p / FEAT).exists())
    if args.systems:
        systems = [s for s in systems if s in args.systems]
    rows = []
    for target in ("sex", "age"):
        if target == "sex":
            spks = sorted(s for s in orig.index if gender.get(s) in ("m", "f"))
            y = np.array([gender[s] == "f" for s in spks], dtype=int)
            if len(set(y)) < 2:
                continue
        else:
            spks = sorted(s for s in orig.index if s in age)
            if len(spks) < 20:
                continue
            y = np.array([age[s] for s in spks], dtype=float)
        seeds = [0] if len(spks) < 40 else list(range(args.seeds))
        for sysname in ["orig"] + systems:
            anon = orig if sysname == "orig" else speaker_feats(f"{ds}_{sysname}", utt2spk)
            if anon is None:
                continue
            for cond in (["orig"] if sysname == "orig" else ["lazy", "matched"]):
                tr_src = orig if cond in ("orig", "lazy") else anon
                te_src = anon
                ok = [i for i, s in enumerate(spks) if s in tr_src.index and s in te_src.index]
                if len(ok) < 10:
                    continue
                S = [spks[i] for i in ok]; Y = y[ok]
                Xtr, Xte = tr_src.loc[S].to_numpy(), te_src.loc[S].to_numpy()
                per_seed = []
                for seed in seeds:
                    pred = np.full(len(S), np.nan)
                    base = np.full(len(S), np.nan)
                    for tr, te in folds(np.arange(len(S)), Y if target == "sex" else None, args.n_folds, seed):
                        if target == "sex":
                            if len(set(Y[tr])) < 2:
                                continue
                            m = make_pipeline(StandardScaler(), LogisticRegression(
                                C=args.C, class_weight="balanced", max_iter=5000))
                            m.fit(Xtr[tr], Y[tr]); pred[te] = m.predict_proba(Xte[te])[:, 1]
                        else:
                            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))
                            m.fit(Xtr[tr], Y[tr]); pred[te] = m.predict(Xte[te])
                            base[te] = Y[tr].mean()
                    k = ~np.isnan(pred)
                    if target == "sex":
                        per_seed.append({"bal_acc": balanced_accuracy_score(Y[k], pred[k] >= 0.5),
                                         "auc": roc_auc_score(Y[k], pred[k])})
                    else:
                        per_seed.append({"mae": np.mean(np.abs(pred[k] - Y[k])),
                                         "mae_chance": np.mean(np.abs(base[k] - Y[k])),
                                         "r": pearsonr(pred[k], Y[k])[0]})
                r = pd.DataFrame(per_seed).mean().to_dict()
                rows.append({"dataset": ds, "target": target, "system": sysname, "condition": cond,
                             "n_spk": len(S), "seeds": len(seeds), **r})
                print(ds, target, sysname, cond, {k2: round(v, 3) for k2, v in r.items()}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--systems", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=0.01, help="logistic regression C (standardized 1024-d input)")
    args = ap.parse_args()
    rows = []
    for ds in args.datasets:
        if not (DATA / ds).exists():
            print(f"{ds}: data/{ds} missing, skipped"); continue
        rows += run(ds, args)
    if not rows:
        sys.exit("no dataset has cached WavLM features yet (run eval_diagnosis.py first)")
    out = EXP / "demographics"
    df = pd.DataFrame(rows)
    write_csv(df, out / "demographics.csv")
    with open(out / "demographics.md", "w", encoding="utf-8") as fh:
        fh.write("# Demographic attribute attack (speaker-level, WavLM-Large layer average)\n\n"
                 "sex: balanced accuracy / AUC (0.5 = chance). age: MAE years (mae_chance = predict the "
                 "training mean), Pearson r. lazy = trained on original speech, matched = trained on the "
                 "system's output.\n")
        for (ds, tg), g in df.groupby(["dataset", "target"]):
            fh.write(f"\n## {ds}: {tg}\n\n" + g.drop(columns=["dataset", "target"]).round(3)
                     .to_markdown(index=False) + "\n")
    print(f"wrote {out / 'demographics.md'}")


if __name__ == "__main__":
    main()
