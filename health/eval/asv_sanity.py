#!/usr/bin/env python3
"""Sanity checks of the ASV evaluator (eval_asv.py), to run before trusting its EERs.

Why: on Saarbruecken the ORIGINAL speech already gives OO EER 41-49 % (near chance), so either the
evaluator is broken or the task is too hard for the model. These checks tell which.

Run in a GPU job from the repo root, after any running eval job has finished (both write the embedding
cache exp/health_eval/asv/_emb/):
    python health/eval/asv_sanity.py saarb_vowel saarb_phrase:saarb_vowel torgo_sentence torgo_word
    sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/asv_sanity.sbatch     # same, as a job

Checks
    1 mapping  per dataset (original data dir; with --map_systems also every anonymized one): --n_map
               random utterances embedded directly (Embedder.direct, no cache) vs the vector eval_asv.py
               uses for that utterance id (VPC extractor, cached). Cosine should be ~1 and the nearest
               cached vector should be the same utterance; otherwise ids and vectors are mixed up and every
               EER is meaningless.
    2 vpc      OO EER on the challenge's own LibriSpeech trial lists (data/<name>_enrolls +
               data/<name>_trials_{f,m,mixed}/trials), the setting the model was built for. Expect a few
               percent; far above that means the model or its install is broken, not the health corpora.
    3 split    each sampled utterance (>= 2 x --min_half s) is cut in two halves; enroll on first halves,
               test on second halves. same_utt: target = the other half of the same recording (same
               session, channel and content: an optimistic floor); same_spk: target = another recording of
               the same speaker. Non-targets: other speakers of the same gender.
    4 oo       OO EER of the eval_asv.py trial lists with mean-of-embeddings enrollment (what the reported
               results use) and with the enrollment audio joined into one signal (eval_asv.py
               --enroll_mode concat), plus the durations involved.
Writes exp/health_eval/asv/_sanity/{sanity.csv, report.txt}.
"""
import argparse
import re
import types

import numpy as np
import pandas as pd

from common import DATA, EXP, REPO, DataDir, enter_repo, load_audio, load_labels, log, original, spk2gender, write_csv


def _unit(M):
    M = np.asarray(M, dtype="float64")
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-12)


def _eer(pos, neg):
    import eval_asv as A
    return round(100 * A.eer(pos, neg), 3) if len(pos) and len(neg) else np.nan


def _dur(labels, u):
    try:
        return float(labels[u].get("duration") or np.nan)
    except (TypeError, ValueError):
        return np.nan


# ----------------------------------------------------------------------------- 1 mapping
def check_mapping(emb, d, n, seed):
    cached = emb(d)
    ids = sorted(u for u in cached if u in d.wav)
    if not ids:
        return dict(check="mapping", data=d.tag, n=0, verdict="no cached embeddings")
    rng = np.random.default_rng(seed)
    pick = rng.choice(ids, size=min(n, len(ids)), replace=False)
    M = _unit(np.stack([cached[u] for u in ids]))
    pos = {u: i for i, u in enumerate(ids)}
    cos, top1 = [], 0
    for u in pick:
        v = _unit(emb.direct(d.wav[u]))
        cos.append(float(M[pos[u]] @ v))
        top1 += int(ids[int(np.argmax(M @ v))] == u)
    ok = min(cos) >= 0.98 and top1 >= 0.95 * len(pick)
    return dict(check="mapping", data=d.tag, n=len(pick), cos_min=round(min(cos), 4),
                cos_median=round(float(np.median(cos)), 4), top1=round(top1 / len(pick), 3),
                verdict="OK" if ok else "PROBLEM: cached vectors do not belong to their utterance ids")


# ----------------------------------------------------------------------------- 2 VPC reference
def vpc_reference(emb, name):
    import eval_asv as A
    enr = DATA / f"{name}_enrolls"
    rx = re.compile(rf"^{re.escape(name)}_trials_(f|m|mixed)$")
    tdirs = sorted(p for p in DATA.glob(f"{name}_trials_*") if rx.match(p.name) and (p / "trials").exists())
    if not (enr / "wav.scp").exists() or not tdirs:
        log(f"vpc {name}: no data/{name}_enrolls or data/{name}_trials_*/trials; skipped")
        return [dict(check="vpc", data=name, verdict="skipped: VPC LibriSpeech data not found")]
    E = DataDir(enr, "orig")
    enroll = {}
    for u, s in E.utt2spk.items():
        enroll.setdefault(s, []).append(u)
    spk_vec = A.mean_enroll(enroll, emb(E))
    rows = []
    for td in tdirs:
        T = DataDir(td, "orig")
        tr = []
        for line in open(td / "trials", encoding="utf-8"):
            p = line.split()
            if len(p) >= 3:
                tr.append((p[0], p[1], p[2] == "target", T.utt2spk.get(p[1], "")))
        trials = pd.DataFrame(tr, columns=["enroll_spk", "test_utt", "target", "test_spk"])
        t = A.score(trials, spk_vec, emb(T))
        e = _eer(t.score[t.target].to_numpy(), t.score[~t.target].to_numpy())
        rows.append(dict(check="vpc", data=td.name, n=len(t), n_target=int(t.target.sum()),
                         trials_dropped=len(trials) - len(t), EER=e,
                         verdict="OK" if e <= 10 else "PROBLEM: the ASV is off on its own reference data"))
        log(f"vpc {td.name}: OO EER {e:.2f} % ({len(t)} trials, {len(trials) - len(t)} dropped)")
    return rows


# ----------------------------------------------------------------------------- 3 split-half
def split_half(emb, ds, n, min_half, seed):
    labels = load_labels(ds)
    d = original(ds)
    g = spk2gender(ds)
    utts = sorted(u for u in d.wav if u in labels and _dur(labels, u) >= 2 * min_half)
    if len({labels[u]["speaker"] for u in utts}) < 2:
        return [dict(check="split", data=ds, verdict=f"skipped: < 2 speakers with >= {2 * min_half} s items")]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(utts, size=min(n, len(utts)), replace=False))
    A_, B_, keep = [], [], []
    for u in pick:
        try:
            x, _ = load_audio(d.wav[u])
        except Exception as e:  # noqa: BLE001
            log(f"  split {u}: {e}")
            continue
        h = len(x) // 2
        A_.append(emb.from_array(x[:h], f"A:{d.tag}:{u}"))
        B_.append(emb.from_array(x[h:], f"B:{d.tag}:{u}"))
        keep.append(u)
    S = _unit(np.stack(A_)) @ _unit(np.stack(B_)).T
    spk = np.array([labels[u]["speaker"] for u in keep])
    gen = np.array([g.get(s, "") for s in spk])
    same_spk = spk[:, None] == spk[None, :]
    same_gen = gen[:, None] == gen[None, :]
    eye = np.eye(len(keep), dtype=bool)
    neg = S[same_gen & ~same_spk]
    half = np.median([_dur(labels, u) / 2 for u in keep])
    rows = []
    for kind, mask in (("same_utt", eye), ("same_spk", same_spk & ~eye)):
        pos = S[mask]
        rows.append(dict(check=f"split_{kind}", data=ds, n=len(keep), n_target=int(mask.sum()),
                         n_nontarget=len(neg), EER=_eer(pos, neg), median_half_s=round(float(half), 2)))
        log(f"split {ds} {kind}: EER {rows[-1]['EER']} % ({mask.sum()} target, {len(neg)} non-target, "
            f"halves ~{half:.2f} s)")
    return rows


# ----------------------------------------------------------------------------- 4 OO, mean vs concat
def oo_modes(emb, spec, max_s):
    import eval_asv as A
    ds, _, enroll_ds = spec.partition(":")
    enroll_ds = enroll_ds or None
    ns = types.SimpleNamespace(enroll_frac=0.5, max_enroll=20, max_test_per_spk=0, cross_gender=False, seed=0)
    enroll, trials, labels = A.build_trials(ds, enroll_ds, ns)
    if trials.empty or not trials.target.any():
        return [dict(check="oo", data=spec, verdict="skipped: no usable trials")]
    o_test = original(ds)
    o_enr = original(enroll_ds) if enroll_ds else o_test
    e_lab = load_labels(enroll_ds) if enroll_ds else labels
    test_emb = emb(o_test)
    test_utts = trials.test_utt.unique()
    enr_tot = [sum(_dur(e_lab, u) for u in us) for us in enroll.values()]
    rows = []
    for mode in ("mean", "concat"):
        spk_vec = (A.mean_enroll(enroll, emb(o_enr)) if mode == "mean"
                   else emb.concat_enroll(o_enr, enroll, max_s))
        t = A.score(trials, spk_vec, test_emb)
        e = _eer(t.score[t.target].to_numpy(), t.score[~t.target].to_numpy())
        rows.append(dict(check=f"oo_{mode}", data=spec, n=len(t), n_target=int(t.target.sum()),
                         n_nontarget=int((~t.target).sum()), EER=e,
                         median_test_s=round(float(np.nanmedian([_dur(labels, u) for u in test_utts])), 2),
                         median_enroll_s=round(float(np.nanmedian(enr_tot)), 2),
                         n_enroll_spk=len(spk_vec)))
        log(f"oo {spec} [{mode}]: EER {e} %")
    m, c = rows[0]["EER"], rows[1]["EER"]
    if np.isfinite(m) and np.isfinite(c):
        if min(m, c) >= 35:
            v = "NOT MEASURABLE: original speakers are near-unverifiable; privacy EERs here carry no information"
        elif c <= m - 5:
            v = "enrollment too short with mean: use eval_asv.py --enroll_mode concat"
        else:
            v = "OK"
        rows[1]["verdict"] = v
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=["saarb_vowel", "saarb_phrase:saarb_vowel",
                                                    "torgo_sentence", "torgo_word"],
                    help="DATASET or DATASET:ENROLL_DS, as for eval_asv.py")
    ap.add_argument("--checks", nargs="+", default=["mapping", "vpc", "split", "oo"],
                    choices=["mapping", "vpc", "split", "oo"])
    ap.add_argument("--vpc", nargs="+", default=["libri_dev", "libri_test"], help="VPC reference data names")
    ap.add_argument("--map_systems", action="store_true", help="mapping check on every anonymized dir too")
    ap.add_argument("--n_map", type=int, default=30)
    ap.add_argument("--n_split", type=int, default=400)
    ap.add_argument("--min_half", type=float, default=0.4, help="split: minimum half length (s)")
    ap.add_argument("--max_enroll_s", type=float, default=60.0)
    ap.add_argument("--asv_model_dir", default=str(REPO / "exp" / "asv_ssl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    enter_repo()
    from pathlib import Path
    import torch
    import eval_asv as A
    from common import discover_systems
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    emb = A.Embedder(Path(args.asv_model_dir), device)

    datasets = [s for s in args.datasets if (DATA / s.partition(":")[0] / "wav.scp").exists()]
    for s in set(args.datasets) - set(datasets):
        log(f"WARNING {s}: no data/{s.partition(':')[0]}/wav.scp; skipped")
    plain = list(dict.fromkeys(s.partition(":")[0] for s in datasets))
    rows = []
    if "mapping" in args.checks:
        for ds in plain:
            dirs = [original(ds)] + (list(discover_systems(ds).values()) if args.map_systems else [])
            for d in dirs:
                r = check_mapping(emb, d, args.n_map, args.seed)
                log(f"mapping {d.tag}: cos min {r.get('cos_min')} median {r.get('cos_median')}, "
                    f"top1 {r.get('top1')} -> {r['verdict']}")
                rows.append(r)
    if "vpc" in args.checks:
        for name in args.vpc:
            rows += vpc_reference(emb, name)
    if "split" in args.checks:
        for ds in plain:
            rows += split_half(emb, ds, args.n_split, args.min_half, args.seed)
    if "oo" in args.checks:
        for spec in datasets:
            rows += oo_modes(emb, spec, args.max_enroll_s)

    out = EXP / "asv" / "_sanity"
    res = pd.DataFrame(rows)
    write_csv(res, out / "sanity.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90):
        txt = res.to_string(index=False)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print("\n" + txt)


if __name__ == "__main__":
    main()
