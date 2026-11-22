"""Cached utterance-level features shared by eval_diagnosis.py and eval_markers.py.

    exp/health_eval/features/<data dir name>/egemaps.csv         88 eGeMAPSv02 functionals per utterance
    exp/health_eval/features/<data dir name>/wavlm_<tag>.npz     per-utterance, per-layer mean-pooled WavLM
    exp/health_eval/features/<data dir name>/trivial.csv         recording-condition features (see trivial())
    exp/health_eval/wer/_hyp/<asr model>/<data dir name>/text    Whisper transcripts, written by eval_wer.py

Caches are incremental: only utterances not yet in the cache are computed. Each cache has a
<cache>.fingerprints file (utt -> audio size:mtime); rows whose audio changed since they were computed
(an anonymizer re-run, prepare_corpus re-run) are recomputed instead of reused, and so is every row of a
cache written before fingerprints existed (once).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXP, REPO, load_audio, log, read_kaldi, save_fingerprints, stale_cached

FEAT = EXP / "features"


# ----------------------------------------------------------------------------- trivial baseline
# Non-speech spectrum: 8 log-spaced bands, 60 Hz - 8 kHz, of the frames classed as silent (shape only:
# the band levels minus their mean; the level itself is noise_floor_db). A room / microphone fingerprint.
NS_EDGES = np.geomspace(60.0, 8000.0, 9)
NS_COLS = [f"nonspeech_b{k + 1}" for k in range(len(NS_EDGES) - 1)]
TRIVIAL_COLS = ["duration_s", "silence_ratio", "pause_rate", "speech_db_mean", "speech_db_sd", "peak_dbfs",
                "noise_floor_db", "dynamic_range_db", "clip_frac", "native_sr_khz"] + NS_COLS
# Subsets for eval_diagnosis.py. timing = how long / how much silence: also a genuine symptom (slow, halting
# speech), so it is not a confound. channel = recording set-up: level, noise, clipping, sample rate,
# non-speech spectrum. Absolute speech level is kept in channel because microphone gain and distance
# dominate it, although hypophonia also lowers it: the channel AUC is an upper bound on pure channel
# leakage. speech_db_sd (loudness variation) is prosody more than channel and is only in `trivial`.
TRIVIAL_SETS = {
    "trivial_timing": ["duration_s", "silence_ratio", "pause_rate"],
    "trivial_channel": ["speech_db_mean", "peak_dbfs", "noise_floor_db", "dynamic_range_db", "clip_frac",
                        "native_sr_khz"] + NS_COLS,
}


def _nonspeech_spectrum(frames, silent, sr):
    if silent.sum() < 5:
        return [np.nan] * len(NS_COLS)
    f = frames[silent].astype("float64")
    f = f * np.hanning(f.shape[1])[None, :]
    p = np.mean(np.abs(np.fft.rfft(f, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(frames.shape[1], 1.0 / sr)
    bands = []
    for lo, hi in zip(NS_EDGES[:-1], NS_EDGES[1:]):
        sel = (freqs >= lo) & (freqs < hi)
        bands.append(10 * np.log10(p[sel].mean() + 1e-20) if sel.any() else np.nan)
    bands = np.array(bands)
    return list(bands - np.nanmean(bands))


def _trivial_utt(x, fs_native, sr=16000):
    """Features a classifier could use without any health information: length, silence, level, channel.
    Frames of 25 ms every 10 ms; a frame is silent when it is more than 25 dB below the utterance's
    95th-percentile frame level. Pauses are silent runs of >= 250 ms between the first and last speech frame."""
    win, hop = int(0.025 * sr), int(0.010 * sr)
    x = np.ascontiguousarray(x, dtype="float32")
    dur = len(x) / sr
    if len(x) < win:
        raise ValueError("too short")
    n = 1 + (len(x) - win) // hop
    frames = np.lib.stride_tricks.as_strided(x, shape=(n, win), strides=(x.strides[0] * hop, x.strides[0]))
    db = 10 * np.log10(np.mean(frames.astype("float64") ** 2, axis=1) + 1e-12)
    hi, lo = np.percentile(db, 95), np.percentile(db, 10)
    silent = db < hi - 25
    speech = np.flatnonzero(~silent)
    n_pauses = 0
    if len(speech) > 1:
        inner = silent[speech[0]:speech[-1] + 1].astype(int)
        edges = np.diff(np.concatenate([[0], inner, [0]]))
        runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        n_pauses = int((runs >= 25).sum())
    sp = db[~silent]
    return [dur, float(silent.mean()), n_pauses / dur, float(sp.mean()), float(sp.std()),
            float(20 * np.log10(np.max(np.abs(x)) + 1e-12)), float(lo), float(hi - lo),
            float(np.mean(np.abs(x) > 0.99)), fs_native / 1000] + _nonspeech_spectrum(frames, silent, sr)


def trivial(d, utts=None):
    """DataFrame indexed by utt with TRIVIAL_COLS, for DataDir d."""
    path = FEAT / d.tag / "trivial.csv"
    utts = [u for u in (utts if utts is not None else d.wav) if u in d.wav]
    cached = pd.read_csv(path, index_col="utt") if path.exists() else None
    if cached is not None and list(cached.columns) != TRIVIAL_COLS:  # written by an older version
        log(f"trivial features: {d.tag}: cache has other columns, recomputing")
        cached = None
    cached, dirty = _drop_stale(d, path, cached, "trivial features")
    todo = [u for u in utts if cached is None or u not in cached.index]
    if not todo and dirty:
        _write_table(d, path, cached)
    if todo:
        log(f"trivial features: {d.tag}: {len(todo)} utterances")
        rows = []
        for u in todo:
            try:
                x, fs = load_audio(d.wav[u])
                rows.append(_trivial_utt(x, fs))
            except Exception as e:  # noqa: BLE001
                log(f"  trivial features failed for {u}: {e}")
                rows.append([np.nan] * len(TRIVIAL_COLS))
        new = pd.DataFrame(rows, index=pd.Index(todo, name="utt"), columns=TRIVIAL_COLS)
        cached = new if cached is None else pd.concat([cached, new])
        _write_table(d, path, cached)
    if cached is None:
        return pd.DataFrame(columns=TRIVIAL_COLS, index=pd.Index([], name="utt"))
    return cached.reindex([u for u in utts if u in cached.index])


def _write_table(d, path, table):
    """Write a cached table and the audio fingerprints of its rows (an emptied table removes the cache)."""
    if table is None or not len(table):
        path.unlink(missing_ok=True)
        save_fingerprints(d, path, [])
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    save_fingerprints(d, path, table.index)


def _drop_stale(d, path, cached, what):
    """Remove from a cached table (indexed by utt) the rows whose audio changed since they were computed
    (common.stale_cached) and the all-NaN rows of earlier failures, so both are recomputed.
    Returns (table or None, whether rows were removed)."""
    if cached is None or not len(cached):
        return cached, False
    stale = stale_cached(d, path, cached.index)
    failed = set(cached.index[cached.isna().all(axis=1)])
    drop = stale | failed
    if not drop:
        return cached, False
    log(f"{what}: {d.tag}: recomputing {len(stale)} rows whose audio changed since they were cached"
        + (f" and {len(failed)} earlier failures" if failed else ""))
    cached = cached.drop(index=list(drop))
    return (cached if len(cached) else None), True


# ----------------------------------------------------------------------------- transcripts (eval_wer.py cache)
def transcripts(d, utts=None, model_tag="whisper-large-v3"):
    """utt -> Whisper transcript of DataDir d, read from eval_wer.py's cache ({} if it has not run).
    Utterances whose transcript is empty are kept with text ''."""
    path = EXP / "wer" / "_hyp" / model_tag / d.tag / "text"
    if not path.exists():
        return {}
    have = read_kaldi(path)
    stale = stale_cached(d, path, have)
    if stale:  # eval_wer.py has not re-transcribed regenerated audio yet: do not attack old transcripts
        log(f"transcripts: {d.tag}: {len(stale)} cached transcripts are older than their audio and are "
            f"ignored (rerun eval_wer.py)")
    utts = utts if utts is not None else list(have)
    return {u: ("" if have[u] == "<empty>" else have[u]) for u in utts if u in have and u not in stale}


# ----------------------------------------------------------------------------- eGeMAPS (openSMILE)
_SMILE = None


def _smile():
    global _SMILE
    if _SMILE is None:
        import opensmile
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    return _SMILE


def egemaps(d, utts=None):
    """DataFrame indexed by utt with the 88 eGeMAPSv02 functionals, for DataDir d."""
    path = FEAT / d.tag / "egemaps.csv"
    utts = [u for u in (utts if utts is not None else d.wav) if u in d.wav]
    cached = pd.read_csv(path, index_col="utt") if path.exists() else None
    cached, dirty = _drop_stale(d, path, cached, "eGeMAPS")
    todo = [u for u in utts if cached is None or u not in cached.index]
    if not todo and dirty:
        _write_table(d, path, cached)
    if todo:
        log(f"eGeMAPS: {d.tag}: {len(todo)} utterances")
        rows, idx = [], []
        for i, u in enumerate(todo):
            try:
                x, _ = load_audio(d.wav[u])
                if len(x) < 1600:  # < 0.1 s: openSMILE returns nothing useful
                    raise ValueError("too short")
                f = _smile().process_signal(x, 16000)
                rows.append(f.iloc[0].to_numpy(dtype="float64"))
            except Exception as e:  # noqa: BLE001
                log(f"  eGeMAPS failed for {u}: {e}")
                rows.append(None)
            idx.append(u)
            if (i + 1) % 500 == 0:
                log(f"  {i + 1}/{len(todo)}")
        if any(r is not None for r in rows):
            cols = list(_smile().feature_names)
            arr = np.array([r if r is not None else np.full(len(cols), np.nan) for r in rows])
            new = pd.DataFrame(arr, index=pd.Index(idx, name="utt"), columns=cols)
            cached = new if cached is None else pd.concat([cached, new])
            _write_table(d, path, cached)
        elif dirty:
            _write_table(d, path, cached)
    if cached is None:
        return pd.DataFrame(index=pd.Index([], name="utt"))
    return cached.reindex([u for u in utts if u in cached.index])


# ----------------------------------------------------------------------------- WavLM
DEFAULT_WAVLM = REPO / "exp" / "asv_ssl" / "WavLM-Large.pt"   # shipped with the VPC ASV model
_WAVLM = {}


def _wavlm(ckpt, device):
    key = (str(ckpt), str(device))
    if key not in _WAVLM:
        import torch
        from evaluation.privacy.asv.WavLM import WavLM, WavLMConfig
        ck = torch.load(str(ckpt), map_location="cpu")
        cfg = WavLMConfig(ck["cfg"])
        m = WavLM(cfg)
        m.load_state_dict(ck["model"])
        m.to(device).eval()
        _WAVLM[key] = (m, cfg)
    return _WAVLM[key]


def _wavlm_utt(x, model, cfg, device, chunk_s=20.0):
    """Mean over time of every transformer layer (0 = CNN/pos-conv input, 1..L = layers) -> [L+1, D]."""
    import torch
    import torch.nn.functional as F
    wav = torch.from_numpy(x).float()
    if cfg.normalize:
        wav = F.layer_norm(wav, wav.shape)
    step = int(chunk_s * 16000)
    sums, n_frames = None, 0
    with torch.no_grad():
        for s in range(0, len(wav), step):
            seg = wav[s:s + step]
            if len(seg) < 400:  # shorter than one WavLM frame
                continue
            (_, layers), _ = model.extract_features(seg[None].to(device), output_layer=cfg.encoder_layers,
                                                     ret_layer_results=True)
            h = torch.stack([lx[:, 0, :] for lx, _ in layers])  # [L+1, T, D]
            sums = h.sum(1) if sums is None else sums + h.sum(1)
            n_frames += h.shape[1]
    if sums is None:
        return None
    return (sums / n_frames).float().cpu().numpy()


def wavlm(d, utts=None, ckpt=DEFAULT_WAVLM, device="cpu"):
    """(utt list, array [N, L+1, D] float32) for DataDir d, cached as float16."""
    ckpt = Path(ckpt)
    path = FEAT / d.tag / f"wavlm_{ckpt.stem}.npz"
    utts = [u for u in (utts if utts is not None else d.wav) if u in d.wav]
    have_u, have_x = [], None
    if path.exists():
        z = np.load(path, allow_pickle=False)
        have_u, have_x = list(z["utts"]), z["X"]
    stale = stale_cached(d, path, have_u) if have_u else set()
    if stale:  # audio regenerated since these rows were computed
        log(f"WavLM: {d.tag}: recomputing {len(stale)} rows whose audio changed since they were cached")
        keep_i = [i for i, u in enumerate(have_u) if u not in stale]
        have_u = [have_u[i] for i in keep_i]
        have_x = have_x[keep_i] if keep_i else None
        if have_u:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, utts=np.array(have_u), X=have_x)
            tmp.replace(path)
        else:
            path.unlink(missing_ok=True)
        save_fingerprints(d, path, have_u)
    have = {u: i for i, u in enumerate(have_u)}
    todo = [u for u in utts if u not in have]
    if todo:
        if not ckpt.exists():
            raise FileNotFoundError(f"WavLM checkpoint {ckpt} not found (pass --wavlm_ckpt)")
        model, cfg = _wavlm(ckpt, device)
        log(f"WavLM ({ckpt.name}) on {device}: {d.tag}: {len(todo)} utterances")
        new_u, new_x = [], []
        for i, u in enumerate(todo):
            try:
                x, _ = load_audio(d.wav[u])
                v = _wavlm_utt(x, model, cfg, device)
            except Exception as e:  # noqa: BLE001
                log(f"  WavLM failed for {u}: {e}")
                v = None
            if v is not None:
                new_u.append(u); new_x.append(v.astype("float16"))
            if (i + 1) % 200 == 0:
                log(f"  {i + 1}/{len(todo)}")
        if new_x:
            X = np.stack(new_x)
            have_x = X if have_x is None else np.concatenate([have_x, X])
            have_u = have_u + new_u
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, utts=np.array(have_u), X=have_x)
            tmp.replace(path)
            save_fingerprints(d, path, have_u)
            have = {u: i for i, u in enumerate(have_u)}
    keep = [u for u in utts if u in have]
    if not keep:
        return [], np.zeros((0, 0, 0), dtype="float32")
    return keep, have_x[[have[u] for u in keep]].astype("float32")
