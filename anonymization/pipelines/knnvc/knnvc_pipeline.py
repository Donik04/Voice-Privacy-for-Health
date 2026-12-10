#!/usr/bin/env python3
"""kNN-VC (Baas, van Niekerk, Kamper, Interspeech 2023) and its resynthesis-only control.

mode: knnvc
    input -> WavLM-Large layer 6 features -> each frame replaced by the mean of its k=4 nearest frames
             (cosine distance) in a target speaker's matching set -> prematched HiFi-GAN -> output
    Target speaker: chosen from the pool CSV (path, speaker, gender[, lang]), same gender as the source
    speaker (spk2gender) and, when the pool has that language, the same language (utt2lang).
    The choice is a deterministic hash of (seed, utterance id) at anon_level utt, or of
    (seed, speaker id) at anon_level spk, so reruns give identical outputs.
mode: resynth
    input -> WavLM-Large layer 6 features -> prematched HiFi-GAN -> output (no matching: the speaker's own
    features are vocoded, the "kNN-VCr" control of Franzreb et al. 2026). Measures what the vocoder alone
    removes, so that loss is not counted as anonymization.

Output loudness (modules.loudness): "source" (default) scales every output to the RMS of its input, so
between-group loudness differences (e.g. hypophonia) are not erased by post-processing; a number
(e.g. -16) normalizes to that many LUFS like the upstream kNN-VC demo; "none" leaves the vocoder output.

Output: data/<dataset><anon_suffix>/ with the dataset's Kaldi files, wav/<utt>.wav (16 kHz, 16 bit) and,
in knnvc mode, utt2target (target speaker per utterance).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .. import Pipeline, get_anon_level_from_config
from utils import (copy_data_dir, create_clean_dir, load_wav_from_scp, read_kaldi_format,
                   save_kaldi_format, setup_logger)

logger = setup_logger(__name__)
SR = 16000
LAYER = 6  # kNN-VC's SPEAKER_INFORMATION_LAYER


def _hash_index(key: str, n: int) -> int:
    return int(hashlib.sha256(key.encode('utf-8')).hexdigest(), 16) % n


def _read_pool(pool_csv: Path):
    import csv
    pool = {}  # speaker -> {'gender', 'lang', 'files'}
    with open(pool_csv, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            s = pool.setdefault(r['speaker'], {'gender': r['gender'].strip().lower()[:1],
                                               'lang': (r.get('lang') or '').strip().lower(), 'files': []})
            s['files'].append(r['path'])
    if not pool:
        raise ValueError(f'empty target pool {pool_csv}')
    return pool


class KnnVCPipeline(Pipeline):
    def __init__(self, config: dict, force_compute: bool = False, devices: list = [0]):
        self.config = config
        self.force_compute = force_compute
        self.m = config['modules']
        self.mode = str(self.m.get('mode', 'knnvc'))
        if self.mode not in ('knnvc', 'resynth'):
            raise ValueError(f"modules.mode must be 'knnvc' or 'resynth', not {self.mode!r}")
        self.device = devices[0] if isinstance(devices[0], torch.device) else torch.device(devices[0])
        self.topk = int(self.m.get('topk', 4))
        self.seed = str(self.m.get('seed', 0))
        self.loudness = str(self.m.get('loudness', 'source'))
        self.max_chunk = int(float(self.m.get('max_chunk_s', 60)) * SR)
        self._load_models()
        self.pool, self.matching = None, {}
        if self.mode == 'knnvc':
            self.pool = _read_pool(Path(self.m['target_pool']))
            self.cache_dir = Path(self.m.get('matching_cache', 'exp/knnvc_targets/feats'))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.vad_level = float(self.m.get('matching_vad_trigger_level', 7))

    # ------------------------------------------------------------------ models
    def _load_models(self):
        repo = Path(self.m.get('repo_dir', 'third_party/knn-vc')).resolve()
        if not (repo / 'matcher.py').is_file():
            raise FileNotFoundError(f'kNN-VC code not found in {repo} (run health/anonymize/knnvc/apply_knnvc_bundle.sh)')
        sys.path.insert(0, str(repo))
        from wavlm.WavLM import WavLM, WavLMConfig
        from hifigan.models import Generator
        from hifigan.utils import AttrDict
        from matcher import KNeighborsVC

        dev = self.device
        ck = torch.load(str(self.m['wavlm_ckpt']), map_location='cpu', weights_only=False)
        wavlm = WavLM(WavLMConfig(ck['cfg']))
        wavlm.load_state_dict(ck['model'])
        wavlm = wavlm.to(dev).eval()
        with open(repo / 'hifigan' / 'config_v1_wavlm.json') as f:
            h = AttrDict(json.load(f))
        gen = Generator(h).to(dev)
        gen.load_state_dict(torch.load(str(self.m['hifigan_ckpt']), map_location=dev, weights_only=False)['generator'])
        gen.eval()
        gen.remove_weight_norm()
        # same objects as torch.hub.load('bshall/knn-vc', 'knn_vc', prematched=True), built from local files
        self.knnvc = KNeighborsVC(wavlm, gen, h, device=str(dev))
        logger.info(f'kNN-VC loaded on {dev} (mode {self.mode})')

    @torch.inference_mode()
    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (1, N) float at 16 kHz -> (frames, 1024). Long inputs go through WavLM in chunks."""
        if x.shape[-1] <= self.max_chunk:
            return self.knnvc.get_features(x, vad_trigger_level=0)
        n = int(np.ceil(x.shape[-1] / self.max_chunk))
        step = int(np.ceil(x.shape[-1] / n))
        return torch.cat([self.knnvc.get_features(x[:, i:i + step], vad_trigger_level=0)
                          for i in range(0, x.shape[-1], step) if x.shape[-1] - i >= 400], dim=0)

    def _vad_trim(self, x: torch.Tensor) -> torch.Tensor:
        """Leading/trailing silence trim used by kNN-VC for matching-set audio (skipped if unavailable)."""
        if self.vad_level <= 1e-3:
            return x
        try:
            import torchaudio.transforms as T
            vad = T.Vad(sample_rate=SR, trigger_level=self.vad_level)
            y = torch.flip(vad(torch.flip(vad(x), (-1,))), (-1,))
            return y if y.shape[-1] >= SR // 2 else x
        except Exception as e:  # torchaudio builds without Vad
            if not getattr(self, '_vad_warned', False):
                logger.warning(f'VAD trimming of the matching set unavailable ({e}); using untrimmed audio')
                self._vad_warned = True
            self.vad_level = 0.0
            return x

    def _matching_set(self, spk: str) -> torch.Tensor:
        if spk in self.matching:
            return self.matching[spk]
        cache = self.cache_dir / f'{spk}.pt'
        if cache.exists():
            feats = torch.load(cache, map_location='cpu', weights_only=True)
        else:
            parts = []
            for p in self.pool[spk]['files']:
                x, sr = load_wav_from_scp(str(p))
                x = x.mean(dim=0, keepdim=True)
                if sr != SR:
                    import torchaudio
                    x = torchaudio.functional.resample(x, sr, SR)
                parts.append(self._features(self._vad_trim(x)).cpu().half())
            feats = torch.cat(parts, dim=0)
            torch.save(feats, cache)
        # kept on the device in float16 (~50 MB per 8 min of target speech; 40 speakers ~ 2 GB)
        self.matching[spk] = feats.to(self.device)
        return self.matching[spk]

    # ------------------------------------------------------------------ targets
    def _targets(self, dataset_path: Path, dataset_name: str, utts):
        level = get_anon_level_from_config(self.m, dataset_name)  # 'utt' or 'spk'
        utt2spk = read_kaldi_format(dataset_path / 'utt2spk')
        spk2gender = read_kaldi_format(dataset_path / 'spk2gender')
        u2l_file = dataset_path / 'utt2lang'
        utt2lang = read_kaldi_format(u2l_file) if u2l_file.exists() else {}
        same_gender = bool(self.m.get('same_gender', True))
        same_lang = bool(self.m.get('same_language', True))
        speakers = sorted(self.pool)
        out, warned = {}, set()
        for u in utts:
            g = str(spk2gender.get(utt2spk[u], '')).lower()[:1]
            lang = str(utt2lang.get(u, '')).lower()
            cand = [s for s in speakers if not same_gender or self.pool[s]['gender'] == g]
            if same_lang and lang:
                in_lang = [s for s in cand if self.pool[s]['lang'] == lang]
                if in_lang:
                    cand = in_lang
                elif (lang, g) not in warned:
                    warned.add((lang, g))
                    logger.warning(f'no "{lang}" speakers of gender {g!r} in the target pool: '
                                   'using targets of any language')
            if not cand:
                raise ValueError(f'no target speaker of gender {g!r} in the pool')
            key = u if level == 'utt' else utt2spk[u]
            out[u] = cand[_hash_index(f'{self.seed}:{key}', len(cand))]
        return out, level

    # ------------------------------------------------------------------ run
    def _level(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.loudness == 'none':
            pass
        elif self.loudness == 'source':
            rx, ry = float(np.sqrt(np.mean(x ** 2))), float(np.sqrt(np.mean(y ** 2)))
            if ry > 1e-8:
                y = y * (rx / ry)
        else:
            import torchaudio
            t = torch.from_numpy(y)[None]
            y = torchaudio.functional.gain(t, float(self.loudness) - torchaudio.functional.loudness(t, SR))[0].numpy()
        peak = float(np.abs(y).max()) if y.size else 0.0
        if peak > 0.999:  # avoid clipping in the 16-bit file
            y = y * (0.999 / peak)
        return y

    @torch.inference_mode()
    def run_anonymization_pipeline(self, datasets):
        suffix = self.m.get('anon_suffix', self.config.get('anon_suffix', f'_{self.mode}'))
        for i, (dataset_name, dataset_path) in enumerate(datasets.items()):
            dataset_path = Path(dataset_path)
            out_dir = Path(str(dataset_path) + str(suffix))
            copy_data_dir(dataset_path, out_dir)
            wav_dir = out_dir / str(self.config.get('results_dir', 'wav'))
            create_clean_dir(wav_dir, force=self.force_compute)
            wav_scp = read_kaldi_format(dataset_path / 'wav.scp', values_as_string=True)
            utts = sorted(wav_scp)
            targets, level = (self._targets(dataset_path, dataset_name, utts) if self.mode == 'knnvc'
                              else ({}, '-'))
            print(f'{i + 1}/{len(datasets)}: {self.mode} on "{dataset_name}" ({len(utts)} utterances'
                  + (f', anon_level {level}, {len(set(targets.values()))} target speakers used)' if targets else ')'))
            new_scp, failed = {}, 0
            for u in tqdm(utts):
                out = wav_dir / f'{u}.wav'
                new_scp[u] = str(out.resolve())
                if out.exists() and not self.force_compute:
                    continue
                try:
                    x, sr = load_wav_from_scp(wav_scp[u])
                    x = x.mean(dim=0, keepdim=True)
                    if sr != SR:
                        import torchaudio
                        x = torchaudio.functional.resample(x, sr, SR)
                    q = self._features(x)
                    if self.mode == 'knnvc':
                        ms = self._matching_set(targets[u]).float()
                        qn, mn = F.normalize(q.float(), dim=-1), F.normalize(ms, dim=-1)
                        # cosine kNN in blocks of query frames (bounded GPU memory for long inputs)
                        feats = torch.cat([ms[(1 - qn[j:j + 2000] @ mn.T).topk(self.topk, largest=False).indices]
                                           .mean(dim=1) for j in range(0, qn.shape[0], 2000)], dim=0)
                    else:
                        feats = q
                    y = self.knnvc.vocode(feats[None].to(self.device)).cpu().squeeze().float().numpy()
                    y = self._level(y, x.squeeze(0).numpy())
                    sf.write(str(out), y, SR, subtype='PCM_16')
                except Exception as e:
                    failed += 1
                    logger.error(f'{u}: {e}')
                    new_scp.pop(u, None)
            save_kaldi_format(new_scp, out_dir / 'wav.scp')
            if targets:
                save_kaldi_format(targets, out_dir / 'utt2target')
            if failed:
                raise RuntimeError(f'{dataset_name}: {failed} of {len(utts)} utterances failed (see the log)')
            logger.info(f'Done: {out_dir}')
