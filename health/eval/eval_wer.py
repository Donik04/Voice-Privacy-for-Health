#!/usr/bin/env python3
"""Evaluator 4: intelligibility (WER / CER) with the challenge's Whisper ASR evaluator.

Reuses evaluation/utility/asr/whisper_asr (InferenceWhisperASR: Whisper-large-v3 through the HF pipeline,
the challenge's transcript normalization). The language is passed explicitly from utt2lang / labels.csv
(the challenge code guesses it from the path, which does not work for these corpora, and has no Italian).

References, per utterance:
    prompt    the prompt text in labels.csv (TORGO, Saarbruecken phrase); bracketed stage directions
              like "[say Ah-P-Eee repeatedly]" are removed
    asr_orig  no prompt (Androids, picture descriptions): Whisper's transcript of the ORIGINAL audio, so
              the WER measures how much anonymization changes what the recognizer hears
The original audio is scored against the prompt too (its WER is the baseline: dysarthric speech has a
high WER before any anonymization). Sustained-vowel tasks are skipped (eval_vowel.py covers them).

Summary per system, reference type and diagnosis group:
    wer, cer, wer_spk_median     corpus-level WER / CER, median per-speaker WER
    wer_ci_lo/hi                 95 % speaker-bootstrap CI (stratified by label; utterances of a speaker
                                 are not independent, so the CI resamples speakers)
    delta_wer, delta_ci_lo/hi    WER(system) - WER(orig) on the same utterances, paired CI (prompt refs)
    sent_acc                     % utterances recognised exactly (after the challenge's normalization)
    word_acc, word_acc_ci_lo/hi  single-word references only (TORGO words): % exactly recognised. A WER of
                                 one-word utterances is mostly 0/100 per item plus insertions; accuracy says
                                 the same thing with less noise
    word_hit                     single-word references: % where the word occurs anywhere in the hypothesis

Writes exp/health_eval/wer/<dataset>/{per_utt.csv, summary.csv}; transcripts are cached in Kaldi format
under exp/health_eval/wer/_hyp/<model>/<data dir>/text.

    python health/eval/eval_wer.py torgo_sentence saarb_phrase androids_reading
"""
import argparse
import re

import numpy as np
import pandas as pd

from common import (EXP, ORIG, REPO, add_common_args, discover_systems, draws_ci, enter_repo, load_labels, log,
                    original, ratio_draws, read_kaldi, restrict_utts, result_name, save_fingerprints,
                    speaker_draws, stale_cached, unit_of, write_csv)

SKIP_TASKS = {"vowel", "sustained", "vowels"}
LOCAL_WHISPER = REPO / "exp/sttts_multi_models/whisper-large-v3/models--openai--whisper-large-v3/snapshots"
BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>")


def default_model():
    if LOCAL_WHISPER.is_dir():
        snaps = sorted(p for p in LOCAL_WHISPER.iterdir() if (p / "config.json").exists())
        if snaps:
            return str(snaps[-1])
    return "openai/whisper-large-v3"


def edit_distance(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)]


SR = 16000
# Whisper loops on short, silence-padded or non-word clips (TORGO single words, "[say Ah-P-Eee
# repeatedly]"). Fluent speech is ~3 words/s (~5 tokens/s), so 8 tokens/s + 16 never truncates a real
# transcript; Whisper's decoder allows 448 tokens including the ~4 prompt tokens.
MAX_WORDS_PER_S = 6.0


def max_tokens(dur):
    return int(min(440, 8 * dur + 16))


def is_loop(tokens, dur):
    """A transcript with an implausible speaking rate that is mostly one repeated word: a Whisper loop."""
    n = len(tokens)
    if n < 8 or not dur or n / dur <= MAX_WORDS_PER_S:
        return False
    return max(tokens.count(t) for t in set(tokens)) >= 0.3 * n


def load_audio(path):
    """Decode a file to a mono float32 16 kHz array for the HF pipeline.

    The challenge evaluator passes file paths, which the HF pipeline decodes with an ffmpeg subprocess;
    on the compute nodes that returned nothing for every file ("Soundfile is either not in the correct
    format or is malformed"), so every transcript came back empty. Decoding here avoids ffmpeg."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio.functional as AF
        x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


class Recognizer:
    def __init__(self, model_path, device, batch_size):
        from evaluation.utility.asr.whisper_asr.inference import InferenceWhisperASR
        log(f"loading Whisper from {model_path} on {device}")
        self.m = InferenceWhisperASR(model_path=model_path, device=device)
        self.bs = batch_size
        self.n_failed = 0

    def _batch(self, paths, lang, max_dur=None):
        kw = {"language": lang} if lang else {}
        if max_dur:  # stop runaway repetition loops ("eepa, eepa, ..." x200) on short clips
            kw["max_new_tokens"] = max_tokens(max_dur)
        pred = self.m.pipe([{"raw": load_audio(p), "sampling_rate": SR} for p in paths],
                           batch_size=len(paths), generate_kwargs=kw)
        if isinstance(pred, dict):
            pred = [pred]
        return [str(p["text"]) for p in pred]

    def _long(self, path, lang):
        kw = {"language": lang} if lang else {}
        res = self.m.pipe({"raw": load_audio(path), "sampling_rate": SR}, chunk_length_s=self.m.chunk_length_s,
                          stride_length_s=self.m.stride_length_s, ignore_warning=True, generate_kwargs=kw)
        return str(res["text"])

    def _fail(self, p, e):
        self.n_failed += 1
        if self.n_failed <= 20:
            log(f"  failed: {p}: {e}")
        elif self.n_failed == 21:
            log("  (further failures not printed)")

    def transcribe(self, items):
        """items: list of (utt, wav path, language) -> {utt: text}"""
        import soundfile as sf
        out = {}
        by_lang = {}
        for u, p, lang in items:
            by_lang.setdefault(lang or None, []).append((u, p))
        for lang, lst in by_lang.items():
            short, long_, dur = [], [], {}
            for u, p in lst:
                try:
                    dur[u] = sf.info(str(p)).duration
                    (long_ if dur[u] > self.m.chunk_length_s else short).append((u, p))
                except Exception:  # noqa: BLE001
                    long_.append((u, p))
            short.sort(key=lambda x: dur[x[0]])  # similar lengths per batch -> tighter token cap
            for i in range(0, len(short), self.bs):
                b = short[i:i + self.bs]
                bmax = max(dur[u] for u, _ in b)
                try:
                    texts = self._batch([p for _, p in b], lang, bmax)
                except Exception as e:  # noqa: BLE001  (fall back to one by one)
                    log(f"  batch failed ({e}); retrying one by one")
                    texts = []
                    for _, p in b:
                        try:
                            texts.append(self._batch([p], lang, bmax)[0])
                        except Exception as e2:  # noqa: BLE001
                            self._fail(p, e2)
                            texts.append(None)
                out.update({u: t for (u, _), t in zip(b, texts) if t is not None})
                if (i // self.bs) % 50 == 0:
                    log(f"  [{lang}] {min(i + self.bs, len(short))}/{len(short)}")
            for u, p in long_:
                try:
                    out[u] = self._long(p, lang)
                except Exception as e:  # noqa: BLE001
                    self._fail(p, e)
        return out

    def tokens(self, text):
        return self.m.plain_text_key([text or ""])[0]


def hyps_for(d, utts, labels, rec, model_tag):
    """Cached transcripts of DataDir d."""
    from utils import save_kaldi_format
    path = EXP / "wer" / "_hyp" / model_tag / d.tag / "text"
    have = read_kaldi(path) if path.exists() else {}
    stale = stale_cached(d, path, have)
    if stale:  # audio regenerated since it was transcribed
        log(f"ASR {d.tag}: {len(stale)} cached transcripts are older than their audio; re-transcribing")
        have = {u: t for u, t in have.items() if u not in stale}
    todo = [u for u in utts if u in d.wav and u not in have]
    if todo:
        log(f"ASR {d.tag}: {len(todo)} utterances")
        have.update(rec.transcribe([(u, str(d.wav[u]), labels[u]["lang"]) for u in todo]))
    if todo or stale:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_kaldi_format({u: (t.replace("\n", " ").strip() or "<empty>") for u, t in have.items()}, path)
        save_fingerprints(d, path, have)
    return {u: ("" if have[u] == "<empty>" else have[u]) for u in utts if u in have}


def score(ref_tok, hyp_tok):
    ref_c, hyp_c = list("".join(ref_tok)), list("".join(hyp_tok))
    return edit_distance(ref_tok, hyp_tok), len(ref_tok), edit_distance(ref_c, hyp_c), len(ref_c)


def agg(g, pos, W, ref=None):
    """Summary of the per-utterance rows g; ref = the original's rows (same reference type) for delta_wer."""
    # looped hypotheses stay in the WER (they are recognition failures) but are counted
    r = {"n_utts": len(g), "n_missing": int((~g.present).sum()), "n_hyp_loop": int(g.hyp_loop.sum()),
         "wer": 100 * g.word_err.sum() / max(g.n_words.sum(), 1),
         "cer": 100 * g.char_err.sum() / max(g.n_chars.sum(), 1),
         "wer_spk_median": float(np.median(
             [100 * s.word_err.sum() / max(s.n_words.sum(), 1) for _, s in g.groupby("speaker")]))}
    r["wer_ci_lo"], r["wer_ci_hi"] = draws_ci(100 * ratio_draws(g.word_err, g.n_words, g.speaker, pos, W))
    r["sent_acc"] = 100 * float(g.exact.mean())
    one = g[g.n_words == 1]
    r["n_single_word"] = len(one)
    if len(one):
        r["word_acc"] = 100 * float(one.exact.mean())
        r["word_acc_ci_lo"], r["word_acc_ci_hi"] = draws_ci(
            100 * ratio_draws(one.exact.astype(float), np.ones(len(one)), one.speaker, pos, W))
        r["word_hit"] = 100 * float(one.ref_hit.mean())
    if ref is not None:
        m = g.merge(ref[["utt", "word_err", "n_words"]], on="utt", suffixes=("", "_o"))
        if len(m):
            r["delta_wer"] = 100 * (m.word_err.sum() / max(m.n_words.sum(), 1)
                                    - m.word_err_o.sum() / max(m.n_words_o.sum(), 1))
            r["delta_ci_lo"], r["delta_ci_hi"] = draws_ci(
                100 * (ratio_draws(m.word_err, m.n_words, m.speaker, pos, W)
                       - ratio_draws(m.word_err_o, m.n_words_o, m.speaker, pos, W)))
    return r


def summary_rows(ds, df, pos, W):
    rows = []
    for (name, rtype), g in df.groupby(["system", "ref_type"]):
        o = df[(df.system == ORIG) & (df.ref_type == rtype)] if name != ORIG else None
        o = o if o is not None and len(o) else None
        rows.append({"dataset": ds, "system": name, "ref_type": rtype, "group": "all", **agg(g, pos, W, o)})
        for lab, gg in g.groupby("label"):
            rows.append({"dataset": ds, "system": name, "ref_type": rtype, "group": f"label{lab}",
                         **agg(gg, pos, W, o[o.label == lab] if o is not None else None)})
    return rows


def add_match_columns(df):
    """exact / ref_hit (and hyp_loop) for a per_utt.csv written before these columns existed."""
    ref, hyp = df.ref.fillna("").astype(str), df.hyp.fillna("").astype(str)
    if "hyp_loop" not in df:
        df["hyp_loop"] = False
    if "exact" not in df:
        df["exact"] = ref.str.split().apply(tuple) == hyp.str.split().apply(tuple)
    if "ref_hit" not in df:
        df["ref_hit"] = [len(r.split()) == 1 and r in h.split() for r, h in zip(ref, hyp)]
    return df


def rescore(ds, utts, labels, args):
    rn = result_name(ds, args)
    out = EXP / "wer" / rn
    if not (out / "per_utt.csv").exists():
        log(f"{ds}: no {out / 'per_utt.csv'} to rescore")
        return
    df = add_match_columns(pd.read_csv(out / "per_utt.csv", keep_default_na=False, na_values=[""]))
    # per_utt.csv written before scoring units existed has the person in `speaker`: rescore per unit
    df["speaker"] = [unit_of(labels, u) if u in labels else s for u, s in zip(df.utt, df.speaker)]
    spks, W = speaker_draws({unit_of(labels, u): labels[u]["label"] for u in utts}, args.n_boot)
    summ = pd.DataFrame(summary_rows(rn, df, {s: i for i, s in enumerate(spks)}, W))
    write_csv(summ, out / "summary.csv")


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--asr_model", default=None, help="HF id or local dir; default: the local whisper-large-v3")
    ap.add_argument("--n_boot", type=int, default=2000, help="speaker bootstrap resamples for the CIs")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute summary.csv from an existing per_utt.csv (no ASR)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    enter_repo()
    import torch
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = args.asr_model or default_model()
    model_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", "whisper-large-v3" if "whisper-large-v3" in model else model)[-60:]
    rec = None

    for ds in args.datasets:
        labels = load_labels(ds)
        orig = original(ds)
        utts = [u for u in orig.wav if u in labels and labels[u].get("task", "").lower() not in SKIP_TASKS]
        if utts and args.utt_list:
            utts = restrict_utts(ds, utts, args)
            if not utts:
                continue
        if not utts:
            log(f"{ds}: only sustained-vowel tasks, nothing to transcribe")
            continue
        if args.rescore:
            rescore(ds, utts, labels, args)
            continue
        systems = discover_systems(ds, args.systems, args.exclude)
        log(f"{ds}: {len(utts)} utts, systems: {', '.join(systems) or 'none'}")
        rec = rec or Recognizer(model, device, args.batch_size)

        hyp_o = hyps_for(orig, utts, labels, rec, model_tag)
        n_text = sum(1 for u in utts if hyp_o.get(u, "").strip())
        if n_text < 0.5 * len(utts):
            raise SystemExit(f"{ds}: Whisper returned text for only {n_text}/{len(utts)} ORIGINAL utterances; "
                             f"ASR is broken, not the anonymizers (see the 'failed:' lines above). Delete "
                             f"{EXP / 'wer' / '_hyp'} before rerunning, it caches the empty transcripts.")
        def dur_of(u):
            try:
                return float(labels[u].get("duration") or 0)
            except ValueError:
                return 0.0

        refs, n_bad_ref = {}, 0
        for u in utts:
            p = BRACKETS.sub(" ", labels[u].get("prompt") or "").strip()
            toks = rec.tokens(p)
            if toks:
                refs[u] = ("prompt", toks)
            else:
                toks = rec.tokens(hyp_o.get(u, ""))
                if is_loop(toks, dur_of(u)):  # a looped transcript of the original is no reference
                    n_bad_ref += 1
                    toks = []
                refs[u] = ("asr_orig", toks)
        if n_bad_ref:
            log(f"{ds}: {n_bad_ref} utterances without a prompt dropped (Whisper looped on the original)")

        rows = []
        for name, d in [(ORIG, orig)] + list(systems.items()):
            hyp = hyp_o if name == ORIG else hyps_for(d, utts, labels, rec, model_tag)
            for u in utts:
                rtype, rtok = refs[u]
                if name == ORIG and rtype == "asr_orig":
                    continue  # the reference is this very transcript
                if not rtok:
                    continue
                present = u in hyp
                htok = rec.tokens(hyp.get(u, ""))  # a missing output counts as all deletions
                we, nw, ce, nc = score(rtok, htok)
                rows.append(dict(system=name, utt=u, speaker=unit_of(labels, u), person=labels[u]["speaker"],
                                 label=labels[u]["label"],
                                 task=labels[u].get("task", ""), lang=labels[u]["lang"], ref_type=rtype,
                                 present=present, hyp_loop=is_loop(htok, dur_of(u)), word_err=we, n_words=nw, char_err=ce, n_chars=nc,
                                 exact=htok == rtok, ref_hit=len(rtok) == 1 and rtok[0] in htok,
                                 ref=" ".join(rtok), hyp=" ".join(htok)))
        df = pd.DataFrame(rows)
        out = EXP / "wer" / result_name(ds, args)
        write_csv(df, out / "per_utt.csv")
        spks, W = speaker_draws({unit_of(labels, u): labels[u]["label"] for u in utts}, args.n_boot)
        pos = {s: i for i, s in enumerate(spks)}
        summ = pd.DataFrame(summary_rows(result_name(ds, args), df, pos, W))
        write_csv(summ, out / "summary.csv")
        with pd.option_context("display.width", 200):
            print(f"\n{ds}: WER % by group")
            print(summ.pivot_table(index="system", columns=["ref_type", "group"], values="wer").round(1).to_string())
            print()


if __name__ == "__main__":
    main()
