#!/usr/bin/env python3
"""Evaluator 2 (main result): diagnosis classifier AUC on original vs anonymized speech.

Features (cached in exp/health_eval/features/):
    egemaps   88 eGeMAPSv02 functionals (openSMILE)
    wavlm     WavLM-Large (the checkpoint shipped with the VPC ASV model), mean-pooled over time;
              --wavlm_layer avg (mean of transformer layers 1..24, default: no layer picked on test data)
              or an integer layer index
    trivial   recording conditions only: duration, silence ratio, pause rate, speech level and spread,
              peak level, noise floor, dynamic range, clipping, native sample rate, non-speech spectrum
              (features.trivial). The floor that any reported leakage has to beat.
    trivial_channel   the recording set-up part of `trivial` (level, noise floor, dynamic range, clipping,
              sample rate, non-speech spectrum): a confound, not health information
    trivial_timing    the timing part (duration, silence ratio, pause rate): also a genuine symptom
    text      transcript attacker (RQ2): word 1-2-gram + character 2-5-gram TF-IDF of the Whisper
              transcript cached by eval_wer.py (run `wer` before `diagnosis`); skipped where there is
              no transcript (sustained vowels, or eval_wer.py not run yet)
    A+B       numeric feature sets joined, e.g. egemaps+trivial_channel (no `text` in a join)
Feature contrasts (contrasts.csv): AUC(A) - AUC(B) on the same speakers with a paired, label-stratified
speaker-bootstrap CI, for every feature vs trivial_channel and vs trivial, and X+trivial_channel vs X:
does a voice attacker beat the recording-condition floor, and what does it add on top of it?
Classifier: imputer -> standardizer -> L2 logistic regression (or RBF SVM), class_weight=balanced,
C chosen by an inner speaker-grouped CV on the training fold only. For `text` the TF-IDF vocabulary is
also fitted on the training fold only.

Evaluation: speaker-independent stratified group K-fold (--folds, 0 = leave-one-speaker-out), repeated
over --seeds. Folds are drawn once per seed from the ORIGINAL speakers and reused for every system,
so all comparisons are paired. Conditions per system (attacker knowledge, proposal A1-A3):
    orig         train original   -> test original     (reference)
    mismatched   train original   -> test anonymized   (A1 lazy: existing model applied to anonymized speech)
    matched      train anonymized -> test anonymized   (A2 informed: same anonymizer, = the clinician's model)
    pooled       train on the training folds of ALL pooled anonymizers -> test this system   (A3 pooled)
    pooled_loo   as pooled, but this system left out of training   (A3, anonymizer unseen by the attacker)
The pool is every system except the McAdams fixed-alpha sweep and a resynthesis control
(--pool_exclude, a regex), or exactly --pool_systems. Speakers keep their fold across systems, so no
test speaker is ever in a pooled training set.
Metrics: utterance-level AUC, speaker-level AUC (mean score per speaker; the headline number),
speaker-level balanced accuracy. Summary: mean/sd over seeds, a 95 % speaker-bootstrap CI on the
seed-averaged scores, the paired bootstrap CI of (system - orig) speaker AUC, and the health-leakage
ratio HLR = (AUC_anon - 0.5) / (AUC_orig - 0.5) with its paired bootstrap CI, reported only where
AUC_orig >= --hlr_min (0.70, as in the proposal).

Writes exp/health_eval/diagnosis/<dataset>/{predictions.csv, metrics_per_seed.csv, summary.csv}.

    python health/eval/eval_diagnosis.py torgo_sentence saarb_phrase
    python health/eval/eval_diagnosis.py androids_reading --features egemaps text --folds 0
    python health/eval/eval_diagnosis.py ipvs_reading --features trivial --pool none
"""
import argparse
import re
import warnings

import numpy as np
import pandas as pd

from common import (EXP, ORIG, add_common_args, bootstrap_ci, discover_systems, draws_ci, enter_repo, load_labels,
                    log, original, restrict_utts, result_name, speaker_draws, unit_of, write_csv)

BASE_FEATURES = ["egemaps", "wavlm", "trivial", "trivial_channel", "trivial_timing", "text"]
FEATURES = ["egemaps", "wavlm", "trivial", "trivial_channel", "trivial_timing", "egemaps+trivial_channel", "text"]
POOL_EXCLUDE = r"^mcadams_a\d+$|resynth|vocoder|control"


def feature_kind(s):
    """argparse type: a base feature or a '+' join of numeric ones."""
    parts = s.split("+")
    bad = [p for p in parts if p not in BASE_FEATURES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown feature {bad[0]!r} (choose from {', '.join(BASE_FEATURES)})")
    if len(parts) > 1 and "text" in parts:
        raise argparse.ArgumentTypeError("`text` cannot be joined with other features")
    return s


def feature_table(kind, d, utts, args):
    """(utt list, X). X is a float matrix, or a 1-D object array of strings for `text`."""
    import features
    if "+" in kind:
        parts = [feature_table(p, d, utts, args) for p in kind.split("+")]
        common = set(parts[0][0]).intersection(*(set(u) for u, _ in parts[1:]))
        keep = [u for u in utts if u in common]
        cols = []
        for u, X in parts:
            pos = {x: i for i, x in enumerate(u)}
            cols.append(X[[pos[x] for x in keep]] if keep else X[:0])
        return keep, np.concatenate(cols, axis=1)
    if kind == "egemaps":
        t = features.egemaps(d, utts)
        return t.index.tolist(), t.to_numpy(dtype="float64")
    if kind.startswith("trivial"):
        t = features.trivial(d, utts)
        if kind != "trivial":
            t = t[features.TRIVIAL_SETS[kind]]
        return t.index.tolist(), t.to_numpy(dtype="float64")
    if kind == "text":
        tx = features.transcripts(d, utts, model_tag=args.asr_tag)
        u = [x for x in utts if x in tx]
        return u, np.array([tx[x] for x in u], dtype=object)
    u, X = features.wavlm(d, utts, ckpt=args.wavlm_ckpt, device=args.device)
    if not len(u):
        return [], np.zeros((0, 0))
    X = X[:, 1:].mean(1) if args.wavlm_layer == "avg" else X[:, int(args.wavlm_layer)]
    return u, X.astype("float64")


def make_model(args, n_train_spk, kind):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if kind == "text":
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
                         TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
        pipe = make_pipeline(vec, LogisticRegression(class_weight="balanced", max_iter=5000))
        Cs = args.text_Cs
    else:
        if args.clf == "svm":
            clf = SVC(kernel="rbf", class_weight="balanced", gamma="scale")
        else:
            clf = LogisticRegression(class_weight="balanced", max_iter=5000)
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
        Cs = args.Cs
    key = f"{pipe.steps[-1][0]}__C"
    inner = min(3, n_train_spk // 2)
    if inner < 2 or len(Cs) == 1:
        pipe.set_params(**{key: Cs[len(Cs) // 2]})
        return pipe, False
    grid = GridSearchCV(pipe, {key: Cs}, scoring="roc_auc",
                        cv=StratifiedGroupKFold(n_splits=inner), n_jobs=args.jobs, error_score=0.5)
    return grid, True


def fit(model_and_flag, X, y, g):
    """Fitted model, or None when a text training set has no vocabulary (all transcripts empty)."""
    model, grouped = model_and_flag
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if grouped:
                model.fit(X, y, groups=g)
            else:
                model.fit(X, y)
        except ValueError as e:
            if "empty vocabulary" in str(e):
                return None
            raise
    return model


def folds_for(spk, y, n_folds, seed):
    """speaker -> fold index (stratified by label, grouped by speaker)."""
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
    if n_folds == 0:
        it = LeaveOneGroupOut().split(spk, y, groups=spk)
    else:
        it = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(spk, y, groups=spk)
    m = {}
    for k, (_, te) in enumerate(it):
        for s in set(spk[te]):
            m[s] = k
    return m


def metrics(df):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    out = {"n_utts": len(df)}
    out["auc_utt"] = roc_auc_score(df.label, df.score) if df.label.nunique() == 2 else np.nan
    s = df.groupby("speaker").agg(label=("label", "first"), score=("score", "mean"))
    out["n_spk"] = len(s)
    out["auc_spk"] = roc_auc_score(s.label, s.score) if s.label.nunique() == 2 else np.nan
    out["bacc_spk"] = balanced_accuracy_score(s.label, (s.score > 0).astype(int)) if s.label.nunique() == 2 else np.nan
    return out


def spk_auc(s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(s.label, s.score) if s.label.nunique() == 2 else np.nan


def summarize(pred, n_boot, hlr_min=0.70):
    from sklearn.metrics import roc_auc_score
    per_seed = (pred.groupby(["feature", "system", "condition", "seed"]).apply(lambda d: pd.Series(metrics(d)))
                .reset_index())
    # seed-averaged speaker scores, for CIs and paired deltas
    spk = (pred.groupby(["feature", "system", "condition", "speaker"])
           .agg(label=("label", "first"), score=("score", "mean")).reset_index())
    rows = []
    for (feat, sysname, cond), grp in per_seed.groupby(["feature", "system", "condition"]):
        s = spk[(spk.feature == feat) & (spk.system == sysname) & (spk.condition == cond)].reset_index(drop=True)
        r = {"feature": feat, "system": sysname, "condition": cond, "n_spk": int(grp.n_spk.max()),
             "n_utts": int(grp.n_utts.max()), "seeds": len(grp)}
        for m in ("auc_spk", "auc_utt", "bacc_spk"):
            r[f"{m}_mean"], r[f"{m}_sd"] = grp[m].mean(), grp[m].std(ddof=1) if len(grp) > 1 else np.nan
        r["auc_spk_avgscore"] = spk_auc(s)
        r["auc_spk_ci_lo"], r["auc_spk_ci_hi"] = bootstrap_ci(lambda i: spk_auc(s.iloc[i]), s.speaker, n_boot)
        ref = spk[(spk.feature == feat) & (spk.system == ORIG)].set_index("speaker")
        if sysname != ORIG and len(ref):
            both = s.set_index("speaker").join(ref[["score"]], rsuffix="_ref", how="inner").reset_index()
            lab, sc, sc_ref = both.label.to_numpy(), both.score.to_numpy(), both.score_ref.to_numpy()

            def delta(i):
                if len(set(lab[i])) < 2:
                    return np.nan
                return roc_auc_score(lab[i], sc[i]) - roc_auc_score(lab[i], sc_ref[i])

            def hlr(i):
                if len(set(lab[i])) < 2:
                    return np.nan
                a, b = roc_auc_score(lab[i], sc[i]), roc_auc_score(lab[i], sc_ref[i])
                return (a - 0.5) / (b - 0.5) if b > 0.55 else np.nan
            r["delta_auc_spk"] = delta(np.arange(len(both)))
            r["delta_ci_lo"], r["delta_ci_hi"] = bootstrap_ci(delta, both.speaker, n_boot)
            auc_ref = spk_auc(both.assign(score=both.score_ref))
            r["auc_orig_paired"] = auc_ref
            if np.isfinite(auc_ref) and auc_ref >= hlr_min:
                r["hlr"] = hlr(np.arange(len(both)))
                r["hlr_ci_lo"], r["hlr_ci_hi"] = bootstrap_ci(hlr, both.speaker, n_boot)
            else:
                r["hlr"] = r["hlr_ci_lo"] = r["hlr_ci_hi"] = np.nan
        rows.append(r)
    return per_seed, pd.DataFrame(rows)


def auc_draws(lab, sc, W):
    """Speaker-level AUC under every resample row of W [n_boot, S] (counts per speaker; ties count 1/2)."""
    lab = np.asarray(lab).astype(int)
    _, inv = np.unique(np.asarray(sc, float), return_inverse=True)
    K = inv.max() + 1
    B = W.shape[0]
    flat = (inv[None, :] + K * np.arange(B)[:, None]).ravel()
    P = np.bincount(flat, (W * (lab == 1)).ravel(), B * K).reshape(B, K)
    N = np.bincount(flat, (W * (lab == 0)).ravel(), B * K).reshape(B, K)
    below = np.cumsum(N, axis=1) - N
    with np.errstate(divide="ignore", invalid="ignore"):
        return (P * (below + 0.5 * N)).sum(1) / (P.sum(1) * N.sum(1))


def contrast_pairs(feats):
    pairs = []
    for f in feats:
        if not f.startswith("trivial"):
            pairs += [(f, b) for b in ("trivial_channel", "trivial") if b in feats]
        if f.endswith("+trivial_channel") and f[:-len("+trivial_channel")] in feats:
            pairs.append((f, f[:-len("+trivial_channel")]))
    return pairs


def contrasts(pred, n_boot, seed=0):
    """AUC(feature A) - AUC(feature B) per system and condition, on the speakers both have, with a paired
    stratified speaker-bootstrap CI (the same resamples for A and B)."""
    spk = (pred.groupby(["feature", "system", "condition", "speaker"])
           .agg(label=("label", "first"), score=("score", "mean")).reset_index())
    pairs = contrast_pairs(sorted(spk.feature.unique()))
    if not pairs:
        return pd.DataFrame()
    spks, W = speaker_draws(spk.drop_duplicates("speaker").set_index("speaker").label.to_dict(), n_boot, seed)
    pos = {s: i for i, s in enumerate(spks)}
    groups = {k: g.set_index("speaker") for k, g in spk.groupby(["feature", "system", "condition"])}
    rows = []
    for fa, fb in pairs:
        for (f, sysname, cond), ga in groups.items():
            gb = groups.get((fb, sysname, cond))
            if f != fa or gb is None:
                continue
            common = ga.index.intersection(gb.index)
            lab = ga.loc[common, "label"].to_numpy()
            if len(set(lab)) < 2:
                continue
            sa, sb = ga.loc[common, "score"].to_numpy(), gb.loc[common, "score"].to_numpy()
            Wc = W[:, [pos[s] for s in common]]
            one = np.ones((1, len(common)))
            a, b = auc_draws(lab, sa, one)[0], auc_draws(lab, sb, one)[0]
            lo, hi = draws_ci(auc_draws(lab, sa, Wc) - auc_draws(lab, sb, Wc))
            rows.append(dict(system=sysname, condition=cond, feature_a=fa, feature_b=fb, n_spk=len(common),
                             auc_a=a, auc_b=b, delta=a - b, delta_ci_lo=lo, delta_ci_hi=hi))
    return pd.DataFrame(rows)


def pool_members(systems, args):
    if args.pool_systems:
        return [n for n in systems if n in args.pool_systems]
    rx = re.compile(args.pool_exclude) if args.pool_exclude else None
    return [n for n in systems if not (rx and rx.search(n))]


def run_dataset(ds, args):
    labels = load_labels(ds)
    orig = original(ds)
    utts = [u for u in orig.wav if u in labels and labels[u]["label"] in (0, 1)]
    dropped = sum(1 for u in orig.wav if u in labels and labels[u]["label"] not in (0, 1))
    if dropped:
        log(f"{ds}: {dropped} utterances without a 0/1 label are ignored")
    utts = restrict_utts(ds, utts, args)
    rn = result_name(ds, args)
    if not utts:
        return
    systems = discover_systems(ds, args.systems, args.exclude)
    pool = pool_members(systems, args) if args.pool != "none" else []
    log(f"{ds}: {len(utts)} utts, {len({labels[u]['speaker'] for u in utts})} speakers, "
        f"systems: {', '.join(systems) or 'none'}")
    if args.pool != "none":
        log(f"{ds}: pooled attacker trains on: {', '.join(pool) or 'none'}")
        if len(pool) < 2:
            log(f"{ds}: fewer than 2 systems to pool; pooled conditions skipped")
            pool = []

    preds = []
    for feat in args.features:
        is_text = feat == "text"
        tabs = {}
        for name, d in [(ORIG, orig)] + list(systems.items()):
            u, X = feature_table(feat, d, utts, args)
            if is_text:
                ok = np.ones(len(u), bool)
            else:
                ok = np.isfinite(X).any(axis=1) if X.size else np.zeros(0, bool)
            tabs[name] = (np.array(u)[ok], X[ok])
            if name != ORIG:
                log(f"  {feat}/{name}: {ok.sum()} of {len(utts)} utterances have features")
        if not len(tabs[ORIG][0]):
            log(f"  {feat}: no features for the original data" +
                (" (no Whisper transcripts: run eval_wer.py first, or a vowel-only task)" if is_text else "") +
                "; skipped")
            continue
        if not is_text:
            u0, X0 = tabs[ORIG]
            keep_cols = ~np.all(np.isnan(X0), axis=0)
            tabs = {k: (u, X[:, keep_cols]) for k, (u, X) in tabs.items()}
        u0, X0 = tabs[ORIG]
        spk0 = np.array([labels[u]["speaker"] for u in u0])
        y0 = np.array([labels[u]["label"] for u in u0])
        n_spk_min = min(len(set(spk0[y0 == c])) for c in (0, 1))
        if n_spk_min < 2:  # also with --folds 0: no AUC without speakers of both classes in every split
            log(f"WARNING {ds}: {feat}: fewer than 2 speakers with features in one class; feature skipped")
            continue
        n_folds = args.folds if args.folds == 0 else min(args.folds, n_spk_min)
        pool_f = [n for n in pool if len(tabs[n][0])]

        seeds = [0] if n_folds == 0 else list(range(args.seeds))
        for seed in seeds:
            spk2fold = folds_for(spk0, y0, n_folds, seed)
            n_f = max(spk2fold.values()) + 1
            log(f"  {feat} seed {seed}: {n_f} folds")
            for k in range(n_f):
                tr_spk = {s for s, f in spk2fold.items() if f != k}

                def split(name):
                    u, X = tabs[name]
                    spk = np.array([labels[x]["speaker"] for x in u])
                    y = np.array([labels[x]["label"] for x in u])
                    tr = np.array([s in tr_spk for s in spk], dtype=bool)
                    te = np.array([spk2fold.get(s) == k for s in spk], dtype=bool)
                    return u, X, y, spk, tr, te

                def record(name, cond, model, u, X, y, spk, te):
                    if model is None or te.sum() == 0:
                        return
                    preds.append(pd.DataFrame({"feature": feat, "system": name, "condition": cond, "seed": seed,
                                               "fold": k, "utt": u[te], "speaker": spk[te],
                                               "unit": [unit_of(labels, x) for x in u[te]], "label": y[te],
                                               "score": model.decision_function(X[te])}))

                def train(parts):
                    """Fit on the training folds of the given splits (concatenated)."""
                    X = np.concatenate([p[1][p[4]] for p in parts], axis=0)
                    y = np.concatenate([p[2][p[4]] for p in parts])
                    g = np.concatenate([p[3][p[4]] for p in parts])
                    if len(set(y)) < 2:
                        return None
                    return fit(make_model(args, len(set(g)), feat), X, y, g)

                S = {name: split(name) for name in [ORIG] + list(systems)}
                u, X, y, spk, tr, te = S[ORIG]
                if len(set(y[tr])) < 2:
                    continue
                m_orig = train([S[ORIG]])
                record(ORIG, "orig", m_orig, u, X, y, spk, te)
                for name in systems:
                    ua, Xa, ya, sa, tra, tea = S[name]
                    record(name, "mismatched", m_orig, ua, Xa, ya, sa, tea)
                    record(name, "matched", train([S[name]]), ua, Xa, ya, sa, tea)

                if pool_f:
                    m_pool = train([S[n] for n in pool_f])
                    for name in systems:
                        ua, Xa, ya, sa, tra, tea = S[name]
                        if args.pool in ("all", "both"):
                            record(name, "pooled", m_pool, ua, Xa, ya, sa, tea)
                        if args.pool in ("loo", "both"):
                            others = [n for n in pool_f if n != name]
                            if name not in pool_f:
                                m_loo = m_pool  # never in the pool: pooled already excludes it
                            elif len(others) >= 1:
                                m_loo = train([S[n] for n in others])
                            else:
                                continue
                            record(name, "pooled_loo", m_loo, ua, Xa, ya, sa, tea)

    if not preds:
        log(f"{ds}: no predictions")
        return
    pred = pd.concat(preds, ignore_index=True)
    out = EXP / "diagnosis" / rn
    write_csv(pred, out / "predictions.csv")
    # Speaker-level metrics are computed per scoring unit: summarize() / contrasts() / metrics() group by the
    # `speaker` column, which is set to the unit here (identical to the speaker unless a speaker carries both
    # labels). The folds above were drawn per person, so the two units of one person share a fold.
    scored = pred.assign(speaker=pred.unit)
    n_split = pred.groupby("speaker").unit.nunique().gt(1).sum()
    if n_split:
        log(f"{ds}: {n_split} speakers with both labels scored as two units each")
    per_seed, summ = summarize(scored, args.n_boot, args.hlr_min)
    per_seed.insert(0, "dataset", rn); summ.insert(0, "dataset", rn)
    write_csv(per_seed, out / "metrics_per_seed.csv")
    write_csv(summ, out / "summary.csv")
    con = contrasts(scored, args.n_boot)
    if len(con):
        con.insert(0, "dataset", rn)
        write_csv(con, out / "contrasts.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        if len(con):
            c = con[((con.system == ORIG) & (con.condition == "orig")) | (con.condition == "matched")]
            c = c.assign(pair=c.feature_a + " - " + c.feature_b)
            print(f"\n{ds}: AUC gain over the recording-condition floor (orig row: original audio; others: matched)")
            print(c.pivot_table(index="system", columns="pair", values="delta").round(3).to_string())
        print(f"\n{ds}: speaker-level AUC (mean over seeds)")
        print(summ.pivot_table(index="system", columns=["feature", "condition"], values="auc_spk_mean")
              .round(3).to_string())
        if summ.get("hlr") is not None and summ.hlr.notna().any():
            print(f"\n{ds}: health-leakage ratio (where original AUC >= {args.hlr_min})")
            print(summ.pivot_table(index="system", columns=["feature", "condition"], values="hlr")
                  .round(2).to_string())
        print()


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--features", nargs="+", default=FEATURES, type=feature_kind,
                    help=f"from {', '.join(BASE_FEATURES)}, or numeric ones joined with '+' "
                         f"(default: {' '.join(FEATURES)})")
    ap.add_argument("--wavlm_layer", default="avg", help="'avg' or a layer index (0 = CNN output)")
    ap.add_argument("--wavlm_ckpt", default=None, help="default: exp/asv_ssl/WavLM-Large.pt")
    ap.add_argument("--asr_tag", default="whisper-large-v3", help="transcript cache of eval_wer.py to use for `text`")
    ap.add_argument("--clf", default="logreg", choices=["logreg", "svm"])
    ap.add_argument("--Cs", nargs="+", type=float, default=[0.001, 0.01, 0.1, 1.0])
    ap.add_argument("--text_Cs", nargs="+", type=float, default=[0.1, 1.0, 10.0, 100.0],
                    help="C grid for the TF-IDF transcript attacker")
    ap.add_argument("--pool", default="both", choices=["none", "all", "loo", "both"],
                    help="A3 pooled attacker: all = pooled, loo = pooled_loo, both (default)")
    ap.add_argument("--pool_systems", nargs="+", default=None, help="exactly these systems form the pool")
    ap.add_argument("--pool_exclude", default=POOL_EXCLUDE,
                    help=f"regex of systems kept out of the pool (default {POOL_EXCLUDE!r}; '' = none)")
    ap.add_argument("--hlr_min", type=float, default=0.70, help="report HLR only where AUC_orig >= this")
    ap.add_argument("--folds", type=int, default=5, help="0 = leave-one-speaker-out")
    ap.add_argument("--seeds", type=int, default=5, help="repetitions of the K-fold split")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=-1, help="parallel jobs for the inner grid search")
    ap.add_argument("--device", default=None, help="for WavLM; default cuda if available")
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
