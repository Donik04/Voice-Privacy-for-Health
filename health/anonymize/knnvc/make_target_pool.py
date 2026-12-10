#!/usr/bin/env python3
"""Build the kNN-VC target-speaker pool CSV (path, speaker, gender, lang, seconds).

Sources (any number, combined):
  --librispeech DIR[:LANG]   a LibriSpeech subset folder (e.g. .../LibriSpeech/dev-clean) with SPEAKERS.TXT
                             one folder up or inside it; flac files. LANG defaults to en.
  --kaldi DIR:LANG           a Kaldi/VPC data dir with wav.scp, utt2spk, spk2gender (e.g. a VPC track-2
                             training set such as data/train_spanish:es) to add same-language targets.

Per speaker, utterances are added in sorted order until --max_minutes (kNN-VC quality saturates around
8 min); speakers with less than --min_minutes are dropped. Then at most --per_gender speakers per
(language, gender) are kept, chosen by a fixed hash so the pool is reproducible.

Usage (repo root):
    python health/anonymize/knnvc/make_target_pool.py --librispeech datasets/corpora/LibriSpeech/dev-clean \
        --out exp/knnvc_targets/pool.csv
"""
import argparse
import collections
import csv
import hashlib
import sys
from pathlib import Path

import soundfile as sf


def duration(path: str) -> float:
    try:
        i = sf.info(path)
        return i.frames / i.samplerate
    except Exception as e:
        print(f'[skip] {path}: {e}', file=sys.stderr)
        return 0.0


def librispeech(root: Path, lang: str):
    spk_txt = next((p for p in (root / 'SPEAKERS.TXT', root.parent / 'SPEAKERS.TXT') if p.is_file()), None)
    if spk_txt is None:
        sys.exit(f'SPEAKERS.TXT not found in {root} or {root.parent}')
    gender = {}
    for line in spk_txt.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith(';') or '|' not in line:
            continue
        parts = [x.strip() for x in line.split('|')]
        if len(parts) >= 3 and parts[1] in ('F', 'M'):
            gender[parts[0]] = parts[1].lower()
    rows = collections.defaultdict(list)
    for f in sorted(root.rglob('*.flac')):
        spk = f.name.split('-')[0]
        if spk in gender:
            rows[f'libri{spk}'].append((str(f.resolve()), gender[spk], lang))
    return rows


def kaldi(d: Path, lang: str):
    def read(name):
        out = {}
        for line in (d / name).read_text(encoding='utf-8').splitlines():
            p = line.split(maxsplit=1)
            if len(p) == 2:
                out[p[0]] = p[1].strip()
        return out
    wav, u2s, s2g = read('wav.scp'), read('utt2spk'), read('spk2gender')
    rows = collections.defaultdict(list)
    for u in sorted(wav):
        if wav[u].endswith('|'):
            continue  # piped entries are not supported here
        s = u2s.get(u)
        g = s2g.get(s, '').lower()[:1]
        if s and g in ('m', 'f'):
            rows[f'{d.name}{s}'.replace('-', '').replace('_', '')].append((wav[u], g, lang))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--librispeech', action='append', default=[], metavar='DIR[:LANG]')
    ap.add_argument('--kaldi', action='append', default=[], metavar='DIR:LANG')
    ap.add_argument('--out', default='exp/knnvc_targets/pool.csv')
    ap.add_argument('--min_minutes', type=float, default=5.0)
    ap.add_argument('--max_minutes', type=float, default=8.0)
    ap.add_argument('--per_gender', type=int, default=20, help='max speakers per (language, gender)')
    args = ap.parse_args()
    if not args.librispeech and not args.kaldi:
        sys.exit('give at least one --librispeech or --kaldi source')

    spk_rows = {}
    for spec in args.librispeech:
        d, _, lang = spec.partition(':')
        spk_rows.update(librispeech(Path(d), lang or 'en'))
    for spec in args.kaldi:
        d, _, lang = spec.rpartition(':')
        if not d:
            sys.exit(f'--kaldi needs DIR:LANG, got {spec!r}')
        spk_rows.update(kaldi(Path(d), lang))

    kept = collections.defaultdict(list)  # (lang, gender) -> [(hash, spk, rows)]
    for spk, rows in spk_rows.items():
        chosen, total = [], 0.0
        for path, g, lang in rows:
            if total >= args.max_minutes * 60:
                break
            dur = duration(path)
            if dur > 0:
                chosen.append((path, g, lang, dur))
                total += dur
        if total >= args.min_minutes * 60:
            h = hashlib.sha256(spk.encode()).hexdigest()
            kept[(chosen[0][2], chosen[0][1])].append((h, spk, chosen))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['path', 'speaker', 'gender', 'lang', 'seconds'])
        for key in sorted(kept):
            for _, spk, chosen in sorted(kept[key])[: args.per_gender]:
                for path, g, lang, dur in chosen:
                    w.writerow([path, spk, g, lang, f'{dur:.2f}'])
                n += 1
            print(f'  {key[0]} {key[1]}: {min(len(kept[key]), args.per_gender)} speakers '
                  f'(of {len(kept[key])} with >= {args.min_minutes:g} min)')
    if n == 0:
        sys.exit('no speaker has enough audio; lower --min_minutes')
    print(f'{out}: {n} target speakers')


if __name__ == '__main__':
    main()
