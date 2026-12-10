"""Shared helpers for the health evaluation scripts (health/eval/*.py).

Conventions (set by health/data/prepare_corpus.py and the VPC pipelines):
    data/<dataset>/                 original 16 kHz data dir: wav.scp utt2spk spk2gender utt2lang labels.csv
    data/<dataset><suffix>/         anonymized copy, same utterance ids, e.g. data/torgo_sentence_BM1/
System name = the suffix without the leading underscore (BM1, mcadams, mcadams_a50, B4, sttts, asrbn_...).
All results go to exp/health_eval/<evaluator>/<dataset>/.
"""
import csv
import os
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]          # <VPC repo>/health/eval/common.py
DATA = REPO / "data"
EXP = REPO / "exp" / "health_eval"
ORIG = "orig"                                       # name used for the original (non-anonymized) data
TARGET_SR = 16000


def enter_repo():
    """Run from the repo root so relative wav paths resolve and the VPC packages import."""
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------- Kaldi data dirs
def read_kaldi(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if parts:
                out[parts[0]] = parts[1] if len(parts) > 1 else ""
    return out


def resolve_wav(entry, data_dir):
    entry = entry.strip()
    if entry.endswith("|"):
        raise ValueError(f"piped wav.scp entries are not supported: {entry[:80]}")
    p = Path(entry)
    if p.is_absolute():
        return p
    for base in (REPO, Path(data_dir)):
        if (base / p).exists():
            return (base / p).resolve()
    return (REPO / p).resolve()


class DataDir:
    """A Kaldi-style data dir. `name` is ORIG or the system name."""

    def __init__(self, path, name):
        self.path = Path(path)
        self.name = name
        self.wav = {u: resolve_wav(v, self.path) for u, v in read_kaldi(self.path / "wav.scp").items()}
        self.utt2spk = read_kaldi(self.path / "utt2spk") if (self.path / "utt2spk").exists() else {}

    @property
    def tag(self):  # unique, filesystem-safe id for caches
        return self.path.name

    def __repr__(self):
        return f"DataDir({self.name}: {self.path}, {len(self.wav)} utts)"


def load_labels(dataset):
    """labels.csv of the original dataset -> dict utt -> row (label as int, lang lower-case)."""
    p = DATA / dataset / "labels.csv"
    if not p.exists():
        sys.exit(f"{p} not found: run health/data/prepare_corpus.py for {dataset} first")
    rows = {}
    for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
        try:
            r["label"] = int(float(r["label"]))
        except (TypeError, ValueError):
            r["label"] = None
        r["lang"] = (r.get("lang") or "").strip().lower()
        rows[r["utt"]] = r
    return rows


def unit_of(labels, utt):
    """Scoring unit of an utterance: labels.csv `unit` (health/data/annotate_labels.py) or else the speaker.
    A speaker recorded under both labels (12 Saarbruecken speakers) is two units, <speaker>_L0 / _L1, so a
    speaker-level score never averages a healthy and a pathological session. Cross-validation folds still
    group by `speaker` (one person never in train and test). The label-stratified speaker bootstrap
    resamples units (a cluster needs one label), so a split person counts as two independent units there."""
    r = labels[utt]
    return r.get("unit") or r["speaker"]


def spk2gender(dataset):
    p = DATA / dataset / "spk2gender"
    return read_kaldi(p) if p.exists() else {}


def discover_systems(dataset, include=None, exclude=()):
    """Every data/<dataset>_*/ with a wav.scp whose utterance ids overlap the original's.
    Returns {system name: DataDir}, sorted by name."""
    orig_utts = set(read_kaldi(DATA / dataset / "wav.scp"))
    found = {}
    for d in sorted(DATA.glob(f"{dataset}_*")):
        if not (d / "wav.scp").is_file():
            continue
        name = d.name[len(dataset) + 1:]
        if include and name not in include:
            continue
        if name in exclude:
            continue
        ids = set(read_kaldi(d / "wav.scp"))
        if not ids & orig_utts:  # another dataset that merely shares the prefix (e.g. torgo_sentence_long)
            continue
        found[name] = DataDir(d, name)
    if include:
        missing = set(include) - set(found)
        if missing:
            log(f"WARNING {dataset}: no output dir for systems {sorted(missing)}")
    return found


def original(dataset):
    return DataDir(DATA / dataset, ORIG)


def add_common_args(ap):
    ap.add_argument("datasets", nargs="+", help="original dataset names (data/<name>), e.g. torgo_sentence")
    ap.add_argument("--systems", nargs="+", default=None,
                    help="only these systems (suffix without '_', e.g. BM1 mcadams_a70); default: all found")
    ap.add_argument("--exclude", nargs="+", default=[], help="systems to skip")
    ap.add_argument("--utt_list", nargs="+", default=None,
                    help="restrict the evaluation to the utterance ids in these files (one id per line, e.g. "
                         "milestone1/EDA-code/outputs/clean/saarb_phrase_matched_utts.txt); results go to "
                         "<evaluator>/<dataset>@<tag>/ so the full-set results are kept")
    ap.add_argument("--tag", default=None,
                    help="name of the --utt_list subset in result dirs and the dataset column (default: subset)")
    return ap


# ----------------------------------------------------------------------------- utterance subsets
_SUBSET = {}


def _subset_ids(args):
    files = getattr(args, "utt_list", None)
    if not files:
        return None
    key = tuple(files)
    if key not in _SUBSET:
        ids = set()
        for f in files:
            with open(f, encoding="utf-8") as fh:
                ids.update(ln.split()[0] for ln in fh if ln.strip() and not ln.startswith("#"))
        if not ids:
            sys.exit(f"--utt_list {' '.join(files)}: no utterance ids")
        _SUBSET[key] = ids
    return _SUBSET[key]


def restrict_utts(ds, utts, args):
    """utts limited to --utt_list (unchanged without it). [] when the list has none of them (the caller
    skips the dataset: one list file may cover only some of the datasets of a run)."""
    ids = _subset_ids(args)
    if ids is None:
        return list(utts)
    utts = list(utts)
    kept = [u for u in utts if u in ids]
    if not kept:
        log(f"WARNING {ds}: none of its {len(utts)} utterances is in --utt_list; dataset skipped")
        return []
    log(f"{ds}: --utt_list keeps {len(kept)} of {len(utts)} utterances (subset '{result_name(ds, args)}')")
    return kept


def result_name(ds, args):
    """Result dir / dataset column for ds: ds, or ds@<tag> when the run is restricted by --utt_list."""
    if not getattr(args, "utt_list", None):
        return ds
    return f"{ds}@{getattr(args, 'tag', None) or 'subset'}"


# ----------------------------------------------------------------------------- cache invalidation
def audio_fingerprint(path):
    """size:mtime of an audio file ('' if missing): changes when the file is regenerated."""
    try:
        st = os.stat(path)
    except OSError:
        return ""
    return f"{st.st_size}:{int(st.st_mtime)}"


def _fp_file(cache_path):
    cache_path = Path(cache_path)
    return cache_path.with_name(cache_path.name + ".fingerprints")


def stale_cached(d, cache_path, cached_utts):
    """Cached utterances of DataDir d whose audio is not the file they were computed from (regenerated
    output, re-run prepare_corpus, or a cache written before fingerprints were recorded)."""
    fp = _fp_file(cache_path)
    old = read_kaldi(fp) if fp.exists() else {}
    return {u for u in cached_utts if u in d.wav and old.get(u) != audio_fingerprint(d.wav[u])}


def save_fingerprints(d, cache_path, cached_utts):
    """Record the audio fingerprints of the utterances now in the cache (kept: entries of other utts)."""
    fp = _fp_file(cache_path)
    old = read_kaldi(fp) if fp.exists() else {}
    keep = set(cached_utts)
    out = {u: v for u, v in old.items() if u in keep}
    out.update({u: audio_fingerprint(d.wav[u]) for u in keep if u in d.wav})
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_name(fp.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(f"{u} {v or '-'}\n" for u, v in sorted(out.items()))
    os.replace(tmp, fp)


def datadir_digest(d):
    """Short digest of every (utt, audio fingerprint) of DataDir d, for caches that cannot be updated per
    utterance (the VPC ASV embedding store): a new digest whenever any file changed."""
    import hashlib
    h = hashlib.md5()
    for u in sorted(d.wav):
        h.update(f"{u} {audio_fingerprint(d.wav[u])}\n".encode())
    return h.hexdigest()[:10]


# ----------------------------------------------------------------------------- audio
def load_audio(path, sr=TARGET_SR):
    """Mono float32 at `sr` (resampled if needed). Returns (x, original_sr)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        g = gcd(fs, sr)
        x = resample_poly(x, sr // g, fs // g).astype("float32")
    return x, fs


# ----------------------------------------------------------------------------- stats
def bootstrap_ci(values_fn, groups, n_boot=2000, seed=0, alpha=0.05):
    """Percentile CI of values_fn(resampled_groups) where groups is an array of cluster ids
    (resampled with replacement). values_fn receives an index array into the original data."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        v = values_fn(idx)
        if v is not None and np.isfinite(v):
            stats.append(v)
    if len(stats) < n_boot * 0.5:
        return np.nan, np.nan
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def speaker_draws(spk_lab, n_boot, seed=0):
    """Speaker bootstrap stratified by label (each label group resampled to its own size).
    spk_lab: {speaker: label}. Returns (speakers [S], W [n_boot, S] float resample counts). Draw it once per
    dataset and reuse it for every system / feature: statistics computed with the same W are paired."""
    spks = sorted(spk_lab)
    lab = np.array([str(spk_lab[s]) for s in spks])
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(spks)))
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        D = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        flat = (D + np.arange(n_boot)[:, None] * len(idx)).ravel()
        W[:, idx] = np.bincount(flat, minlength=n_boot * len(idx)).reshape(n_boot, len(idx))
    return spks, W


def ratio_draws(num, den, spk, pos, W):
    """sum(num) / sum(den) under every resample row of W; spk = speaker of each item, pos = {speaker: column}."""
    si = np.array([pos[s] for s in spk], dtype=int)
    S = W.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ np.bincount(si, np.asarray(num, float), S)) / (W @ np.bincount(si, np.asarray(den, float), S))


def draws_ci(x, alpha=0.05, min_frac=0.5):
    """Percentile CI of bootstrap draws (nan when fewer than min_frac of them are finite)."""
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if not len(f) or len(f) < min_frac * len(x):
        return np.nan, np.nan
    return float(np.quantile(f, alpha / 2)), float(np.quantile(f, 1 - alpha / 2))


def write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    log(f"wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
