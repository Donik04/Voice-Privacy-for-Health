#!/usr/bin/env python3
"""Evaluator 3: clinical acoustic markers, original vs anonymized.

Per utterance (Praat via parselmouth, same analysis settings for original and anonymized audio):
    f0_mean_hz, f0_sd_st, f0_range_st (5-95 %), voiced_frac
    jitter_local_pct, jitter_rap_pct, shimmer_local_pct, shimmer_local_db, hnr_db, cpps_db
    f1_hz, f2_hz, f3_hz            (Burg, mean over voiced frames)
    speech_rate, articulation_rate (syllable nuclei / s, de Jong & Wempe 2009), pause_ratio
                                   (rate markers are skipped for sustained-vowel tasks)
plus a subset of the openSMILE eGeMAPSv02 functionals (prefix smile_, cached in exp/health_eval/features).

Pitch range: two-pass (Hirst 2011): 60-700 Hz first, then 0.75*q25 .. 1.5*q75 of that pass, so it
adapts to the anonymized voice instead of assuming the original speaker's range.

For each system and marker it reports
    agreement        Pearson r, Spearman rho, Lin's CCC between original and anonymized values of the
                     same utterance, CCC of speaker means, median relative difference
    group effect     Hedges' g (label 1 vs 0, on speaker means), Mann-Whitney p (and Benjamini-Hochberg
                     across markers), the retention g_anon / g_orig and delta_g = g_anon - g_orig:
                     does the marker still separate patients from controls?
    uncertainty      95 % percentile CIs from a speaker bootstrap stratified by label (--n_boot; the
                     same resamples for every system and marker, so system comparisons are paired):
                     g_orig, g_anon, delta_g, retention, ccc_utt, ccc_spk
    effect gating    retention is only interpretable where the original audio shows a group difference:
                     effect_ok = |g_orig| >= --min_effect and the CI of g_orig excludes 0.
                     retention_gated = retention where effect_ok, and retention_class:
                         no_baseline_effect   not effect_ok (report delta_g instead)
                         reversed             CI of g_anon excludes 0 with the opposite sign
                         lost                 CI of g_anon includes 0
                         amplified            retention CI above 1 (the anonymizer widens the gap)
                         attenuated           retention CI below 1
                         retained             retention CI includes 1
                     Retention > 1 is not an error: an anonymizer can widen a group difference.
    McAdams sweep    for systems mcadams_a<NN>: per effect_ok marker, retention vs alpha, the bootstrap
                     CI of its least-squares slope, and how many adjacent steps go down with a CI that
                     excludes 0 (non-monotonic beyond noise) -> sweep.csv

Writes exp/health_eval/markers/<dataset>/{values.csv, agreement.csv, sweep.csv}.

    python health/eval/eval_markers.py torgo_sentence saarb_vowel --jobs 16
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import (EXP, ORIG, add_common_args, discover_systems, draws_ci, enter_repo, load_audio, load_labels,
                    log, original, restrict_utts, result_name, save_fingerprints, speaker_draws, stale_cached,
                    unit_of, write_csv)

PRAAT = ["f0_mean_hz", "f0_sd_st", "f0_range_st", "voiced_frac", "jitter_local_pct", "jitter_rap_pct",
         "shimmer_local_pct", "shimmer_local_db", "hnr_db", "cpps_db", "f1_hz", "f2_hz", "f3_hz",
         "speech_rate", "articulation_rate", "pause_ratio"]
SMILE = {  # eGeMAPSv02 functional -> short name
    "F0semitoneFrom27.5Hz_sma3nz_amean": "smile_f0_mean_st",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": "smile_f0_cov",
    "jitterLocal_sma3nz_amean": "smile_jitter",
    "shimmerLocaldB_sma3nz_amean": "smile_shimmer_db",
    "HNRdBACF_sma3nz_amean": "smile_hnr_db",
    "F1frequency_sma3nz_amean": "smile_f1_hz",
    "F2frequency_sma3nz_amean": "smile_f2_hz",
    "F3frequency_sma3nz_amean": "smile_f3_hz",
    "loudness_sma3_amean": "smile_loudness",
    "alphaRatioV_sma3nz_amean": "smile_alpha_ratio",
    "hammarbergIndexV_sma3nz_amean": "smile_hammarberg",
    "slopeV0-500_sma3nz_amean": "smile_slope_0_500",
    "VoicedSegmentsPerSec": "smile_voiced_seg_per_s",
    "MeanUnvoicedSegmentLength": "smile_mean_unvoiced_len",
}
NO_RATE_TASKS = {"vowel", "sustained", "a", "vowels"}


# ----------------------------------------------------------------------------- Praat measures
def _call(*a):
    from parselmouth.praat import call
    return call(*a)


def _cpps(snd):
    """CPPS with the AVQI settings (Maryn & Weenink 2015). Avoid the 'Robust slow' fit: ~100x slower."""
    pcg = _call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50)
    for args in (("no", 0.01, 0.001, 60, 330, 0.05, "Parabolic", 0.001, 0.0, "Straight", "Robust"),
                 (False, 0.01, 0.001, 60, 330, 0.05, "Parabolic", 0.001, 0, "Straight", "Robust")):
        try:
            return float(_call(pcg, "Get CPPS", *args))
        except Exception:  # noqa: BLE001  (argument list differs between Praat versions)
            continue
    return np.nan


def _syllable_nuclei(snd, pitch, silence_db=-25.0, min_dip=2.0, min_pause=0.3):
    """de Jong & Wempe (2009) syllable nuclei: intensity peaks above threshold, separated by a dip of
    >= min_dip dB, and voiced. Returns (n_syll, speaking time, phonation time)."""
    inten = snd.to_intensity(minimum_pitch=50.0)
    v = inten.values[0]
    t = np.array([inten.get_time_from_frame_number(i + 1) for i in range(len(v))])
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    thr = max(np.quantile(v, 0.99) + silence_db, v.min())
    sounding = v > thr
    if not sounding.any():
        return 0, 0.0, 0.0
    dt = t[1] - t[0]
    first, last = np.flatnonzero(sounding)[[0, -1]]
    speak_time = (last - first + 1) * dt
    # pauses: silent runs >= min_pause inside the speaking span
    pause = 0.0
    run = 0
    for s in sounding[first:last + 1]:
        if not s:
            run += 1
        else:
            if run * dt >= min_pause:
                pause += run * dt
            run = 0
    phon_time = speak_time - pause
    peaks = [i for i in range(1, len(v) - 1) if v[i] > v[i - 1] and v[i] >= v[i + 1] and v[i] > thr]
    kept = []
    for j, i in enumerate(peaks):
        nxt = peaks[j + 1] if j + 1 < len(peaks) else None
        if nxt is not None:
            if v[i] - v[i:nxt + 1].min() < min_dip:
                continue
        kept.append(i)
    n = 0
    for i in kept:
        f0 = pitch.get_value_at_time(t[i])
        if f0 is not None and np.isfinite(f0) and f0 > 0:
            n += 1
    return n, speak_time, phon_time


def praat_markers(path, task):
    import parselmouth
    out = dict.fromkeys(PRAAT, np.nan)
    try:
        x, _ = load_audio(path)
        if len(x) < 0.2 * 16000 or np.abs(x).max() < 1e-4:
            return out
        snd = parselmouth.Sound(x.astype("float64"), sampling_frequency=16000)
        p1 = snd.to_pitch_cc(pitch_floor=60.0, pitch_ceiling=700.0)
        f = p1.selected_array["frequency"]
        f = f[f > 0]
        if len(f) < 5:
            return out
        floor = max(50.0, 0.75 * np.quantile(f, 0.25))
        ceil = min(1000.0, max(floor + 50, 1.5 * np.quantile(f, 0.75)))
        pitch = snd.to_pitch_cc(pitch_floor=floor, pitch_ceiling=ceil)
        f0 = pitch.selected_array["frequency"]
        voiced = f0 > 0
        out["voiced_frac"] = float(voiced.mean())
        if voiced.sum() >= 3:
            st = 12 * np.log2(f0[voiced] / 100.0)
            out["f0_mean_hz"] = float(np.mean(f0[voiced]))
            out["f0_sd_st"] = float(np.std(st))
            out["f0_range_st"] = float(np.quantile(st, 0.95) - np.quantile(st, 0.05))
        pp = _call([snd, pitch], "To PointProcess (cc)")
        out["jitter_local_pct"] = 100 * _call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["jitter_rap_pct"] = 100 * _call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer_local_pct"] = 100 * _call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shimmer_local_db"] = _call([snd, pp], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=floor, silence_threshold=0.1,
                                     periods_per_window=1.0)
        hv = harm.values[0]
        hv = hv[hv > -199]  # Praat marks unvoiced frames with -200
        out["hnr_db"] = float(hv.mean()) if len(hv) else np.nan
        out["cpps_db"] = _cpps(snd)
        # formants: voiced frames only; 5 formants up to 5 kHz (male) / 5.5 kHz (female-range F0)
        max_f = 5500.0 if np.median(f0[voiced]) > 160 else 5000.0
        fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_f)
        times = pitch.xs()[voiced]
        for k in (1, 2, 3):
            vals = np.array([fm.get_value_at_time(k, tt) for tt in times], dtype="float64")
            vals = vals[np.isfinite(vals)]
            out[f"f{k}_hz"] = float(np.mean(vals)) if len(vals) else np.nan
        if (task or "").lower() not in NO_RATE_TASKS:
            n, speak, phon = _syllable_nuclei(snd, pitch)
            if speak and speak > 0:
                out["speech_rate"] = n / speak
                out["articulation_rate"] = n / phon if phon > 0 else np.nan
                out["pause_ratio"] = 1 - phon / speak
    except Exception as e:  # noqa: BLE001
        out["_error"] = str(e)[:200]
    for k, v in list(out.items()):
        if k != "_error" and v is not None and not np.isfinite(v):
            out[k] = np.nan
    return out


def _job(a):
    utt, path, task = a
    return utt, praat_markers(path, task)


def measure(d, utts, labels, jobs, force):
    """Praat + eGeMAPS markers for DataDir d -> DataFrame indexed by utt (cached per data dir)."""
    from features import egemaps
    cache = EXP / "markers" / "_cache" / f"{d.tag}.csv"
    have = pd.read_csv(cache, index_col="utt") if cache.exists() and not force else None
    stale = set()
    if have is not None:
        stale = stale_cached(d, cache, have.index)  # audio regenerated since these rows were measured
        if stale:
            log(f"Praat markers: {d.tag}: recomputing {len(stale)} rows whose audio changed since they were cached")
            have = have.drop(index=list(stale))
            if not len(have):
                have = None
    todo = [u for u in utts if u in d.wav and (have is None or u not in have.index)]
    if todo:
        log(f"Praat markers: {d.tag}: {len(todo)} utterances, {jobs} jobs")
        work = [(u, str(d.wav[u]), labels[u].get("task", "")) for u in todo]
        res = {}
        if jobs > 1:
            with ProcessPoolExecutor(jobs) as ex:
                for i, (u, r) in enumerate(ex.map(_job, work, chunksize=8)):
                    res[u] = r
                    if (i + 1) % 1000 == 0:
                        log(f"  {i + 1}/{len(work)}")
        else:
            res = dict(map(_job, work))
        new = pd.DataFrame.from_dict(res, orient="index")
        new.index.name = "utt"
        if "_error" in new:
            errs = new["_error"].dropna()
            if len(errs):
                log(f"  {len(errs)} utterances raised errors, e.g. {errs.index[0]}: {errs.iloc[0]}")
            new = new.drop(columns="_error")
        have = new if have is None else pd.concat([have, new])
        cache.parent.mkdir(parents=True, exist_ok=True)
        have.to_csv(cache)
        save_fingerprints(d, cache, have.index)
    elif have is not None and stale:
        have.to_csv(cache)
        save_fingerprints(d, cache, have.index)
    if have is None:
        have = pd.DataFrame(index=pd.Index([], name="utt"))
    praat = have.reindex([u for u in utts if u in d.wav])
    sm = egemaps(d, list(praat.index))
    sm = sm.reindex(columns=list(SMILE)).rename(columns=SMILE)
    return praat.join(sm)


# ----------------------------------------------------------------------------- statistics
def ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return np.nan
    va, vb = a.var(), b.var()
    cov = np.mean((a - a.mean()) * (b - b.mean()))
    den = va + vb + (a.mean() - b.mean()) ** 2
    return float(2 * cov / den) if den > 0 else np.nan


def hedges_g(x1, x0):
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float)
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * x1.var(ddof=1) + (n0 - 1) * x0.var(ddof=1)) / (n1 + n0 - 2))
    if sp == 0:
        return np.nan
    return float((x1.mean() - x0.mean()) / sp * (1 - 3 / (4 * (n1 + n0) - 9)))


def group_effect(vals, spk, lab):
    from scipy.stats import mannwhitneyu
    df = pd.DataFrame({"v": vals, "spk": spk, "lab": lab}).dropna()
    m = df.groupby("spk").agg(v=("v", "mean"), lab=("lab", "first"))
    x1, x0 = m.v[m.lab == 1].to_numpy(), m.v[m.lab == 0].to_numpy()
    g = hedges_g(x1, x0)
    try:
        p = float(mannwhitneyu(x1, x0).pvalue) if len(x1) >= 2 and len(x0) >= 2 else np.nan
    except ValueError:
        p = np.nan
    return g, p, len(x1), len(x0)


def labelled_draws(spk_lab, n_boot, seed):
    """Speaker bootstrap stratified by label over the speakers labelled 0/1, shared by every system and
    marker of a dataset. Returns (speakers [S], labels [S], W [n_boot, S])."""
    spks, W = speaker_draws({s: v for s, v in spk_lab.items() if v in (0, 1)}, n_boot, seed)
    return spks, np.array([spk_lab[s] for s in spks], dtype=int), W


def _g_boot(m, lab, W):
    """Hedges' g (label 1 vs 0) of speaker values m [S] (nan = no value) under every resample row of W."""
    ok = np.isfinite(m)
    x = np.where(ok, m - (np.nanmean(m) if ok.any() else 0.0), 0.0)
    st = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for c in (0, 1):
            sel = (ok & (lab == c)).astype(float)
            n = W @ sel
            mean = (W @ (x * sel)) / n
            var = (W @ (x * x * sel) - n * mean ** 2) / (n - 1)
            st[c] = (n, mean, var)
        (n1, m1, v1), (n0, m0, v0) = st[1], st[0]
        sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2))
        g = (m1 - m0) / sp * (1 - 3 / (4 * (n1 + n0) - 9))
    g[(n1 < 2) | (n0 < 2) | ~np.isfinite(g)] = np.nan
    return g


def _ccc_boot(st, W):
    """CCC under every resample, from per-speaker sums st [S, 6] = n, Sa, Sb, Saa, Sbb, Sab (centered data)."""
    T = W @ st
    with np.errstate(divide="ignore", invalid="ignore"):
        n = T[:, 0]
        ma, mb = T[:, 1] / n, T[:, 2] / n
        va, vb = T[:, 3] / n - ma ** 2, T[:, 4] / n - mb ** 2
        cov = T[:, 5] / n - ma * mb
        return 2 * cov / (va + vb + (ma - mb) ** 2)


_ci = draws_ci


def boot_stats(a, b, si, slab, W, with_ccc):
    """Bootstrap draws for one (system, marker): utterance values a (orig), b (anon), speaker index si into
    the shared draws (-1 = speaker not in the draws). Returns {name: [n_boot] array}."""
    keep = si >= 0
    a, b, si = a[keep], b[keep], si[keep]
    S = W.shape[1]
    cnt = np.bincount(si, minlength=S).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ma = np.bincount(si, a, S) / cnt
        mb = np.bincount(si, b, S) / cnt
    out = {"g_orig": _g_boot(ma, slab, W), "g_anon": _g_boot(mb, slab, W)}
    if with_ccc and len(a) >= 3:
        c = 0.5 * (a.mean() + b.mean())  # ONE shift for both, so the orig-anon mean difference stays in the CCC
        ca, cb = a - c, b - c
        st = np.stack([cnt, np.bincount(si, ca, S), np.bincount(si, cb, S), np.bincount(si, ca * ca, S),
                       np.bincount(si, cb * cb, S), np.bincount(si, ca * cb, S)], axis=1)
        out["ccc_utt"] = _ccc_boot(st, W)
        has = cnt > 0
        sa, sb = np.where(has, ma - c, 0.0), np.where(has, mb - c, 0.0)
        st = np.stack([has.astype(float), sa, sb, sa * sa, sb * sb, sa * sb], axis=1)
        out["ccc_spk"] = _ccc_boot(st, W)
    return out


def bh(p):
    """Benjamini-Hochberg adjusted p-values (nan kept)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q = p[ok]
        o = np.argsort(q)
        adj = q[o] * len(q) / np.arange(1, len(q) + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        r = np.empty_like(q); r[o] = np.minimum(adj, 1.0)
        out[ok] = r
    return out


def retention_class(r):
    if not r.get("effect_ok"):
        return "no_baseline_effect"
    lo, hi, s = r.get("g_anon_ci_lo"), r.get("g_anon_ci_hi"), np.sign(r["g_orig"])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unknown"
    if (s > 0 and hi < 0) or (s < 0 and lo > 0):
        return "reversed"
    if lo <= 0 <= hi:
        return "lost"
    if np.isfinite(r.get("retention_ci_lo", np.nan)) and r["retention_ci_lo"] > 1:
        return "amplified"
    if np.isfinite(r.get("retention_ci_hi", np.nan)) and r["retention_ci_hi"] < 1:
        return "attenuated"
    return "retained"


def compare(ds, tables, labels, n_boot=2000, min_effect=0.5, seed=0):
    """-> (agreement DataFrame, {(system, marker): bootstrap retention draws})"""
    import warnings
    from scipy.stats import pearsonr, spearmanr
    warnings.filterwarnings("ignore", message=".*constant.*")
    o = tables[ORIG]
    spk_lab = {unit_of(labels, u): labels[u]["label"] for u in o.index}  # unit: one label each
    spks, slab, W = labelled_draws(spk_lab, max(n_boot, 1), seed)
    spos = {s: i for i, s in enumerate(spks)}
    rows, ret_draws = [], {}
    for name, t in tables.items():
        common = o.index.intersection(t.index)
        spk = np.array([unit_of(labels, u) for u in common])
        lab = np.array([labels[u]["label"] if labels[u]["label"] is not None else np.nan for u in common],
                       dtype=float)
        si = np.array([spos.get(s, -1) for s in spk], dtype=int)
        for m in o.columns:
            a, b = o.loc[common, m].to_numpy(float), t.loc[common, m].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            g_o, p_o, n1, n0 = group_effect(a[ok], spk[ok], lab[ok])
            g_a, p_a, _, _ = group_effect(b[ok], spk[ok], lab[ok])
            r = dict(dataset=ds, system=name, marker=m, n_utts=int(ok.sum()), n_spk_label1=n1, n_spk_label0=n0,
                     mean_orig=np.nanmean(a[ok]) if ok.any() else np.nan,
                     mean_anon=np.nanmean(b[ok]) if ok.any() else np.nan,
                     g_orig=g_o, p_orig=p_o, g_anon=g_a, p_anon=p_a,
                     retention=g_a / g_o if np.isfinite(g_o) and abs(g_o) > 1e-9 else np.nan,
                     delta_g=g_a - g_o if np.isfinite(g_a) and np.isfinite(g_o) else np.nan,
                     sign_kept=bool(np.sign(g_a) == np.sign(g_o)) if np.isfinite(g_a) and np.isfinite(g_o) else None)
            if name != ORIG and ok.sum() >= 3:
                aa, bb = a[ok], b[ok]
                r["pearson_r"] = pearsonr(aa, bb)[0] if aa.std() > 0 and bb.std() > 0 else np.nan
                r["spearman_rho"] = spearmanr(aa, bb)[0]
                r["ccc_utt"] = ccc(aa, bb)
                sm = pd.DataFrame({"a": aa, "b": bb, "s": spk[ok]}).groupby("s").mean()
                r["ccc_spk"] = ccc(sm.a, sm.b)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = np.abs(bb - aa) / np.abs(aa)
                r["median_rel_diff"] = float(np.nanmedian(rel[np.isfinite(rel)])) if np.isfinite(rel).any() else np.nan
            if n_boot and ok.sum() >= 4:
                bs = boot_stats(a[ok], b[ok], si[ok], slab, W, with_ccc=name != ORIG)
                for k in ("g_orig", "g_anon", "ccc_utt", "ccc_spk"):
                    if k in bs:
                        r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = _ci(bs[k])
                r["delta_g_ci_lo"], r["delta_g_ci_hi"] = _ci(bs["g_anon"] - bs["g_orig"])
                lo, hi = r["g_orig_ci_lo"], r["g_orig_ci_hi"]
                r["effect_ok"] = bool(np.isfinite(g_o) and abs(g_o) >= min_effect and np.isfinite(lo)
                                      and (lo > 0 or hi < 0))
                if r["effect_ok"]:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rb = bs["g_anon"] / bs["g_orig"]
                    r["retention_ci_lo"], r["retention_ci_hi"] = _ci(rb)
                    ret_draws[(name, m)] = rb
            elif n_boot:
                r["effect_ok"] = False
            if n_boot:
                r["retention_gated"] = r["retention"] if r.get("effect_ok") else np.nan
                r["retention_class"] = retention_class(r)
            rows.append(r)
    df = pd.DataFrame(rows)
    for col in ("p_orig", "p_anon"):  # BH across markers, within each system
        df[f"{col}_fdr"] = df.groupby("system")[col].transform(lambda p: pd.Series(bh(p.to_numpy()), index=p.index))
    return df, ret_draws


SWEEP = re.compile(r"^mcadams_a(\d+)$")


def sweep_table(ds, agr, ret_draws):
    """Retention vs McAdams alpha for every effect_ok marker: point values, bootstrap CI of the slope, and
    adjacent decreases whose bootstrap CI excludes 0."""
    syst = sorted(((int(SWEEP.match(s).group(1)) / 100, s) for s in agr.system.unique() if SWEEP.match(s)))
    if len(syst) < 3:
        return pd.DataFrame()
    alphas = np.array([a for a, _ in syst])
    rows = []
    for m in agr.marker.unique():
        if not all((s, m) in ret_draws for _, s in syst):
            continue
        R = np.stack([ret_draws[(s, m)] for _, s in syst], axis=1)  # [n_boot, n_alpha], paired draws
        pt = [float(agr[(agr.system == s) & (agr.marker == m)].retention.iloc[0]) for _, s in syst]
        x = alphas - alphas.mean()
        with np.errstate(invalid="ignore"):
            slopes = (R - np.nanmean(R, axis=1, keepdims=True)) @ x / (x @ x)
        lo, hi = _ci(slopes)
        steps = np.diff(R, axis=1)
        sig_down = sum(1 for k in range(steps.shape[1]) if _ci(steps[:, k])[1] < 0)
        from scipy.stats import spearmanr
        rows.append(dict(dataset=ds, marker=m, alphas=" ".join(f"{a:.2f}" for a in alphas),
                         retention=" ".join(f"{v:.3f}" for v in pt),
                         spearman_alpha=float(spearmanr(alphas, pt)[0]) if np.isfinite(pt).all() else np.nan,
                         slope=float(np.polyfit(alphas, pt, 1)[0]) if np.isfinite(pt).all() else np.nan,
                         slope_ci_lo=lo, slope_ci_hi=hi,
                         n_steps_down=int(np.sum(np.diff(pt) < 0)), n_steps_down_sig=sig_down))
    return pd.DataFrame(rows)


def tables_from_values(path, include=None, exclude=()):
    """{system: DataFrame indexed by utt with the marker columns} from a values.csv written earlier."""
    v = pd.read_csv(path)
    cols = [c for c in v.columns if c not in ("system", "utt", "speaker", "label")]
    out = {}
    for name, g in v.groupby("system", sort=False):
        if name != ORIG and ((include and name not in include) or name in exclude):
            continue
        out[name] = g.set_index("utt")[cols]
    if ORIG not in out:
        raise SystemExit(f"{path}: no '{ORIG}' rows")
    return {ORIG: out.pop(ORIG), **dict(sorted(out.items()))}


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="recompute the Praat cache")
    ap.add_argument("--n_boot", type=int, default=2000, help="speaker bootstrap resamples for the CIs (0 = none)")
    ap.add_argument("--min_effect", type=float, default=0.5,
                    help="|g_orig| needed (with a CI excluding 0) before retention is interpreted")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from_values", action="store_true",
                    help="recompute the statistics from an existing values.csv (no audio, no Praat)")
    args = ap.parse_args()
    enter_repo()

    for ds in args.datasets:
        labels = load_labels(ds)
        out = EXP / "markers" / result_name(ds, args)
        if args.from_values:
            src = out / "values.csv"
            if not src.exists() and args.utt_list:  # subset of a full run's values
                src = EXP / "markers" / ds / "values.csv"
            tables = tables_from_values(src, args.systems, args.exclude)
            if args.utt_list:
                keep = set(restrict_utts(ds, tables[ORIG].index, args))
                if not keep:
                    continue
                tables = {k: v[v.index.isin(keep)] for k, v in tables.items()}
            log(f"{ds}: statistics from {src}, systems: {', '.join(tables)}")
        else:
            orig = original(ds)
            utts = restrict_utts(ds, [u for u in orig.wav if u in labels], args)
            if not utts:
                continue
            systems = discover_systems(ds, args.systems, args.exclude)
            log(f"{ds}: {len(utts)} utts, systems: {', '.join(systems) or 'none'}")
            tables = {ORIG: measure(orig, utts, labels, args.jobs, args.force)}
            for name, d in systems.items():
                tables[name] = measure(d, utts, labels, args.jobs, args.force)
            vals = pd.concat({k: v for k, v in tables.items()}, names=["system", "utt"]).reset_index()
            vals.insert(2, "speaker", vals.utt.map(lambda u: labels[u]["speaker"]))
            vals.insert(3, "label", vals.utt.map(lambda u: labels[u]["label"]))
            write_csv(vals, out / "values.csv")
        agr, ret_draws = compare(result_name(ds, args), tables, labels, args.n_boot, args.min_effect, args.seed)
        write_csv(agr, out / "agreement.csv")
        sw = sweep_table(result_name(ds, args), agr, ret_draws)
        if len(sw):
            write_csv(sw, out / "sweep.csv")
        if args.n_boot:
            cls = agr[agr.system != ORIG].pivot_table(index="system", columns="retention_class", values="marker",
                                                      aggfunc="count", fill_value=0)
            print(f"\n{ds}: markers per retention class (effect gate |g_orig| >= {args.min_effect}, CI excl. 0)\n"
                  f"{cls.to_string()}")

        show = agr[agr.marker.isin(["f0_mean_hz", "jitter_local_pct", "shimmer_local_pct", "hnr_db",
                                    "cpps_db", "f2_hz", "speech_rate"])]
        piv = show.pivot_table(index="marker", columns="system", values="ccc_utt")
        if not piv.empty:
            print(f"\n{ds}: utterance-level CCC (original vs anonymized)\n{piv.round(2).to_string()}")
        piv = show.pivot_table(index="marker", columns="system", values="g_anon")
        print(f"\n{ds}: Hedges' g, label 1 vs 0 (orig column = original audio)\n{piv.round(2).to_string()}\n")


if __name__ == "__main__":
    main()
