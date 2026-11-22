#!/usr/bin/env python3
"""Evaluator 1: privacy, speaker verification EER with the challenge's ASV model.

Reuses the VPC 2026 ASV evaluator: the ECAPA-TDNN + WavLM-Large model in exp/asv_ssl (vec_type ecapa_ssl),
its embedding extraction (evaluation/privacy/asv/speaker_extraction.py), speaker-level enrollment
(mean of utterance embeddings), cosine scoring and SpeechBrain's EER.

Trial lists are built per corpus (the challenge ships them only for LibriSpeech/MLS), in the VPC
`trials` format "<enroll speaker> <test utt> target|nontarget":
    within a dataset    each speaker with >= 2 utterances: a seeded random --enroll_frac of them
                        (at least 1, at most --max_enroll) enrolls, the rest are test utterances
    DATASET:ENROLL_DS   every utterance of DATASET is a test utterance; speakers are enrolled with
                        their utterances from ENROLL_DS (same corpus, matched by the raw speaker id).
                        Needed when speakers have a single recording per task, e.g.
                        androids_reading:androids_interview, saarb_phrase:saarb_vowel
    every test utterance is scored against every enrolled speaker of the same gender (VPC convention;
    --cross_gender to drop the restriction).
Attack scenarios (as in the challenge):
    OO  original enroll  / original test   (ASV baseline, no anonymization)
    OA  original enroll  / anonymized test (ignorant attacker)
    AA  anonymized enroll / anonymized test (lazy-informed attacker, same pretrained ASV)
EER is reported over all trials and within each diagnosis group (both speakers label 0 / both label 1),
since privacy can differ between patients and controls. Higher EER = more privacy (50 % = chance).

Enrollment (--enroll_mode):
    mean     the mean of the speaker's utterance embeddings (VPC convention, default)
    concat   one embedding of the speaker's enrollment audio joined into one signal (at most
             --max_enroll_s seconds). For corpora with short items (1-s sustained vowels) where a mean of
             short-utterance embeddings is a weak speaker model. Results go to asv/<dir>__concat/.
Check the ASV itself first with health/eval/asv_sanity.py (id-vector mapping, VPC LibriSpeech
reference EER, split-half EER, mean vs concat enrollment).

Not done here: the challenge's semi-informed attacker that retrains the ASV on anonymized training data;
the corpora are too small for that, so AA is the strongest attacker evaluated.

Writes exp/health_eval/asv/<dataset>/{trials, enroll_spk2utt, results.csv[, scores/*.csv]}.

    python health/eval/eval_asv.py torgo_sentence androids_reading:androids_interview saarb_phrase:saarb_vowel
"""
import argparse
import hashlib

import numpy as np
import pandas as pd

from common import (DATA, EXP, ORIG, REPO, add_common_args, datadir_digest, discover_systems, enter_repo,
                    load_labels, log, original, read_kaldi, restrict_utts, result_name, spk2gender, write_csv)


def raw_spk(s):
    return s.split("-", 1)[1] if "-" in s else s


def seeded_rng(seed, key):
    return np.random.default_rng(int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:8], 16))


def build_trials(test_ds, enroll_ds, args):
    """-> (enroll: {spk: [enroll utts]}, trials: DataFrame[enroll_spk, test_utt, target, test_spk])."""
    labels = load_labels(test_ds)
    test_wav = read_kaldi(DATA / test_ds / "wav.scp")
    utt2spk = {u: labels[u]["speaker"] for u in restrict_utts(test_ds, [u for u in test_wav if u in labels], args)}
    g = spk2gender(test_ds)
    by_spk = {}
    for u, s in sorted(utt2spk.items()):
        by_spk.setdefault(s, []).append(u)

    enroll, test = {}, {}
    if enroll_ds is None:
        for s, us in by_spk.items():
            if len(us) < 2:
                continue
            us = list(us)
            seeded_rng(args.seed, s).shuffle(us)
            k = int(round(len(us) * args.enroll_frac))
            k = max(1, min(k, args.max_enroll, len(us) - 1))
            enroll[s], test[s] = sorted(us[:k]), sorted(us[k:])
        n_skip = sum(1 for us in by_spk.values() if len(us) < 2)
        if n_skip:
            log(f"  {n_skip} of {len(by_spk)} speakers have a single utterance and are not used "
                f"(use {test_ds}:<other dataset> for cross-task enrollment)")
    else:
        e_lab = load_labels(enroll_ds)
        e_wav = read_kaldi(DATA / enroll_ds / "wav.scp")
        e_by_raw = {}
        for u in sorted(e_wav):
            if u in e_lab:
                e_by_raw.setdefault(raw_spk(e_lab[u]["speaker"]), []).append(u)
        for s, us in by_spk.items():
            eu = list(e_by_raw.get(raw_spk(s), []))
            if not eu:
                continue
            seeded_rng(args.seed, s).shuffle(eu)
            enroll[s], test[s] = sorted(eu[:args.max_enroll]), us
        log(f"  {len(enroll)} of {len(by_spk)} speakers found in {enroll_ds} for enrollment")

    if args.max_test_per_spk:
        for s in test:
            us = list(test[s]); seeded_rng(args.seed + 1, s).shuffle(us)
            test[s] = sorted(us[:args.max_test_per_spk])
    rows = []
    for ts, us in test.items():
        for es in enroll:
            if not args.cross_gender and g.get(es) != g.get(ts):
                continue
            for u in us:
                rows.append((es, u, es == ts, ts))
    trials = pd.DataFrame(rows, columns=["enroll_spk", "test_utt", "target", "test_spk"])
    return enroll, trials, labels


class Embedder:
    """The challenge's ASV embedding extractor (ECAPA-TDNN + WavLM, exp/asv_ssl)."""

    def __init__(self, model_dir, device):
        from evaluation.privacy.asv.speaker_extraction import SpeakerExtraction
        from utils import scan_checkpoint
        model_dir = scan_checkpoint(model_dir, "CKPT+") or model_dir
        for f in ("embedding_model.ckpt", "WavLM-Large.pt"):
            if not (model_dir / f).exists():
                raise SystemExit(f"{model_dir / f} not found: download the VPC ASV model "
                                 "(01_download_data_model_track2.sh, model=asv_ssl)")
        log(f"ASV model: {model_dir} on {device}")
        self.device = device
        self.ex = SpeakerExtraction(results_dir=EXP / "asv" / "_emb", devices=[device],
                                    settings={"vec_type": "ecapa_ssl", "emb_level": "utt",
                                              "emb_model_path": model_dir})
        self.extractor = self.ex.extractors[0][0]  # [device][vec_type]
        self.cache = {}
        self.tmp = EXP / "asv" / "_tmp"

    def __call__(self, d):
        if d.tag not in self.cache:
            if not (d.path / "spk2gender").exists():
                raise SystemExit(f"{d.path}/spk2gender missing (needed by the VPC extractor)")
            # the extractor's store is keyed by this name and reused as is: the digest of the audio files
            # makes a regenerated output dir (e.g. B4 re-run with another voice mapping) a new store
            emb = self.ex.extract_speakers(dataset_path=d.path, dataset_name=f"{d.tag}__{datadir_digest(d)}",
                                           emb_level="utt")
            V = emb.vectors.detach().cpu().numpy() if hasattr(emb.vectors, "detach") else np.asarray(emb.vectors)
            self.cache[d.tag] = {u: V[int(i)] for u, i in emb.identifiers2idx.items()}
        return self.cache[d.tag]

    def direct(self, path):
        """Embedding of one file computed now, bypassing the extractor's cache, with the same steps as
        evaluation/privacy/asv/speaker_extraction.extraction_job (torchaudio.load, normalize_wave,
        extract_vector; the WavLM branch re-reads the file from `path`)."""
        import torch
        import torchaudio
        from evaluation.privacy.asv.utils import normalize_wave
        signal, fs = torchaudio.load(str(path))
        norm = normalize_wave(signal, fs, device=self.device)
        with torch.no_grad():
            v = self.extractor.extract_vector(audio=norm, sr=fs, wav_path=str(path))
        return v.detach().float().cpu().numpy().reshape(-1)

    def from_array(self, x, name="x"):
        """Embedding of a 16 kHz mono float signal (written to a temporary WAV: the WavLM branch reads files)."""
        import soundfile as sf
        self.tmp.mkdir(parents=True, exist_ok=True)
        p = self.tmp / f"{hashlib.md5(name.encode()).hexdigest()}.wav"
        sf.write(str(p), np.asarray(x, dtype="float32"), 16000, subtype="FLOAT")
        try:
            return self.direct(p)
        finally:
            p.unlink(missing_ok=True)

    def concat_enroll(self, d, enroll, max_s=60.0):
        """{speaker: embedding of its enrollment utterances of DataDir d joined into one signal}.
        Utterances are taken in the given order until max_s seconds. Cached per data dir and enroll list."""
        from common import load_audio
        key = hashlib.md5(repr(sorted((s, tuple(us)) for s, us in enroll.items())).encode()
                          + f"{max_s}:{datadir_digest(d)}".encode()).hexdigest()[:12]
        cache = EXP / "asv" / "_emb_concat" / d.tag / f"{key}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            return {s: v for s, v in zip(z["spk"], z["X"])}
        out, n = {}, 0
        log(f"  concat enrollment: {d.tag}: {len(enroll)} speakers")
        for s, us in sorted(enroll.items()):
            parts, tot = [], 0.0
            for u in us:
                if u not in d.wav:
                    continue
                try:
                    x, _ = load_audio(d.wav[u])
                except Exception as e:  # noqa: BLE001
                    log(f"    unreadable {u}: {e}")
                    continue
                parts.append(x); tot += len(x) / 16000
                if tot >= max_s:
                    break
            if not parts:
                continue
            x = np.concatenate(parts)[:int(max_s * 16000)]
            out[s] = self.from_array(x, f"{d.tag}:{s}")
            n += 1
            if n % 200 == 0:
                log(f"    {n}/{len(enroll)}")
        if out:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, spk=np.array(list(out)), X=np.stack(list(out.values())))
        return out


def mean_enroll(enroll, enroll_emb):
    """{speaker: mean of its enrollment utterance embeddings} (VPC convention)."""
    spk_vec = {}
    for s, us in enroll.items():
        vs = [enroll_emb[u] for u in us if u in enroll_emb]
        if vs:
            spk_vec[s] = np.mean(vs, axis=0)
    return spk_vec


def eer(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    try:
        import torch
        from speechbrain.utils.metric_stats import EER
        return float(EER(torch.tensor(pos), torch.tensor(neg))[0])
    except ImportError:  # same definition, without SpeechBrain
        thr = np.sort(np.concatenate([pos, neg]))
        frr = np.searchsorted(np.sort(pos), thr, side="left") / len(pos)
        far = 1 - np.searchsorted(np.sort(neg), thr, side="left") / len(neg)
        i = np.argmin(np.abs(frr - far))
        return float((frr[i] + far[i]) / 2)


def score(trials, spk_vec, test_emb):
    """Cosine score of every trial. spk_vec: {enrolled speaker: vector}, test_emb: {utt: vector}."""
    ok = trials.enroll_spk.isin(spk_vec.keys()) & trials.test_utt.isin(test_emb.keys())
    t = trials[ok].copy()
    if t.empty:
        return t.assign(score=[])
    E = np.stack([spk_vec[s] for s in t.enroll_spk]); T = np.stack([test_emb[u] for u in t.test_utt])
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    t["score"] = np.einsum("ij,ij->i", E, T)
    return t


def results_for(t, spk_label, ds, system, scenario, n_all):
    rows = []
    for grp, mask in [("all", np.ones(len(t), bool)),
                      ("label0", (t.enroll_spk.map(spk_label) == 0) & (t.test_spk.map(spk_label) == 0)),
                      ("label1", (t.enroll_spk.map(spk_label) == 1) & (t.test_spk.map(spk_label) == 1))]:
        s = t[np.asarray(mask)]
        pos, neg = s.score[s.target].to_numpy(), s.score[~s.target].to_numpy()
        rows.append(dict(dataset=ds, system=system, scenario=scenario, group=grp,
                         EER=round(100 * eer(pos, neg), 3) if len(pos) and len(neg) else np.nan,
                         n_target=len(pos), n_nontarget=len(neg), n_spk=s.test_spk.nunique(),
                         trials_dropped=n_all - len(t) if grp == "all" else np.nan))
    return rows


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--asv_model_dir", default=str(REPO / "exp" / "asv_ssl"))
    ap.add_argument("--enroll_frac", type=float, default=0.5)
    ap.add_argument("--max_enroll", type=int, default=20, help="max enrollment utterances per speaker")
    ap.add_argument("--max_test_per_spk", type=int, default=0, help="cap test utterances per speaker (0 = all)")
    ap.add_argument("--enroll_mode", default="mean", choices=["mean", "concat"],
                    help="mean of utterance embeddings (VPC) or one embedding of the joined enrollment audio")
    ap.add_argument("--max_enroll_s", type=float, default=60.0, help="concat: max seconds of enrollment audio")
    ap.add_argument("--cross_gender", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenarios", nargs="+", default=["OO", "OA", "AA"], choices=["OO", "OA", "AA"])
    ap.add_argument("--save_scores", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    enter_repo()
    from pathlib import Path
    import torch
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    emb = Embedder(Path(args.asv_model_dir), device)

    for spec in args.datasets:
        ds, _, enroll_ds = spec.partition(":")
        enroll_ds = enroll_ds or None
        if enroll_ds == ds:
            raise SystemExit(f"{spec}: enrollment dataset must differ from the test dataset")
        log(f"{ds}: trials" + (f" (enrollment from {enroll_ds})" if enroll_ds else ""))
        enroll, trials, labels = build_trials(ds, enroll_ds, args)
        if trials.empty or not trials.target.any():
            log(f"WARNING {ds}: no usable trials, skipping")
            continue
        rn = result_name(ds, args)
        out = EXP / "asv" / ((rn if not enroll_ds else f"{rn}__enroll_{enroll_ds}")
                             + ("__concat" if args.enroll_mode == "concat" else ""))
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "trials", "w", encoding="utf-8") as f:
            for r in trials.itertuples():
                f.write(f"{r.enroll_spk} {r.test_utt} {'target' if r.target else 'nontarget'}\n")
        with open(out / "enroll_spk2utt", "w", encoding="utf-8") as f:
            for s, us in sorted(enroll.items()):
                f.write(f"{s} {' '.join(us)}\n")
        log(f"  {len(enroll)} enrolled speakers, {int(trials.target.sum())} target / "
            f"{int((~trials.target).sum())} non-target trials")
        spk_label = {r["speaker"]: r["label"] for r in labels.values()}

        test_sys = discover_systems(ds, args.systems, args.exclude)
        enr_sys = discover_systems(enroll_ds, args.systems, args.exclude) if enroll_ds else test_sys
        o_test = original(ds)
        o_enr = original(enroll_ds) if enroll_ds else o_test
        rows = []

        def run(system, scenario, e_dir, t_dir):
            if args.enroll_mode == "concat":
                spk_vec = emb.concat_enroll(e_dir, enroll, args.max_enroll_s)
            else:
                spk_vec = mean_enroll(enroll, emb(e_dir))
            t = score(trials, spk_vec, emb(t_dir))
            rows.extend(results_for(t, spk_label, rn, system, scenario, len(trials)))
            r = rows[-3]
            log(f"  {system:>14s} {scenario}: EER {r['EER']:6.2f} %  ({r['n_target']} tgt, {r['n_nontarget']} non)")
            if args.save_scores:
                write_csv(t, out / "scores" / f"{system}_{scenario}.csv")
            # keep what is done so far: a crash on a later system no longer loses the finished ones
            write_csv(pd.DataFrame(rows), out / "results.partial.csv")

        if "OO" in args.scenarios:
            run(ORIG, "OO", o_enr, o_test)
        for name, d in test_sys.items():
            if "OA" in args.scenarios:
                run(name, "OA", o_enr, d)
            if "AA" in args.scenarios:
                if name in enr_sys:
                    run(name, "AA", enr_sys[name], d)
                else:
                    log(f"  {name}: no data/{enroll_ds}_{name}/ -> AA skipped")
        res = pd.DataFrame(rows)
        if enroll_ds:
            res.insert(1, "enroll_dataset", enroll_ds)
        res.insert(len(res.columns), "enroll_mode", args.enroll_mode)
        write_csv(res, out / "results.csv")
        with pd.option_context("display.width", 200):
            print(f"\n{spec}: EER %\n" + res.pivot_table(index="system", columns=["scenario", "group"],
                                                          values="EER").round(2).to_string() + "\n")


if __name__ == "__main__":
    main()
