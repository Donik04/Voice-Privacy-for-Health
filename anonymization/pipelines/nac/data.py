from torch.utils.data import Dataset
from typing import Union
import os
import random
import json
import hashlib

OFFICIAL_MAPPING_DIR = 'exp/nac_mappings/speaker_mappings'
GENERATED_MAPPING_DIR = 'exp/nac_mappings/generated'


def _read_utt2spk(utt2spk_file):
    utt2spk = {}
    with open(utt2spk_file, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                utt2spk[parts[0]] = parts[1]
    return utt2spk


def _test_tools_enabled():
    return os.getenv('VPC_TEST_TOOLS', 'False').lower() == 'true'


def _voice_for_speaker(speaker, voices, seed):
    # Depends only on (seed, speaker, voice set): the same speaker gets the same proxy voice in every
    # dataset/subset (e.g. _enrolls and _trials), on every rerun, and when speakers are added later.
    digest = hashlib.sha256(f'{seed}:{speaker}'.encode('utf-8')).hexdigest()
    return voices[int(digest, 16) % len(voices)]


def _person_of(spk_ids):
    """Speaker id -> the person it names, for hashing voices.

    health/data/prepare_corpus.py prefixes every speaker with its dataset ('saarbphrase-1', 'saarbvowel-1'), so
    hashing the full id would give the same person a different Bark voice in each task of a corpus, and
    the cross-task ASV attack (eval_asv.py enrolls saarb_phrase speakers from saarb_vowel, matched by the
    id without that prefix) would no longer test a speaker-level mapping. When every speaker of the dataset
    carries the same '<prefix>-', the prefix is dropped; other ids (VPC data) are used unchanged.
    """
    prefixes = {s.split('-', 1)[0] if '-' in s else None for s in spk_ids}
    if len(prefixes) == 1 and None not in prefixes:
        return lambda s: s.split('-', 1)[1]
    return lambda s: s


def nac_ds_type(dataset_name):
    """ds_type used to parse speakers from utterance ids; only matters for official VPC mappings."""
    return 'iemocap' if 'iemocap' in dataset_name.lower() else 'libri'


def _write_atomic(path, write):
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        write(f)
    os.replace(tmp, path)  # atomic, in case two jobs resolve the same dataset at once


def resolve_speaker_mapping(dataset_name, dataset_path, voice_dir, mapping_dir=None, seed=0, level='utt'):
    """
    Returns (mapping_file, utt2spk_file) for a dataset.

    - VPC datasets with a pre-computed official mapping (exp/nac_mappings/speaker_mappings/
      speaker_mapping_<name>.json) use it unchanged; speakers are parsed from utterance ids as before
      (utt2spk_file is None).
    - Any other dataset (e.g. the health corpora) gets a generated mapping. The Bark voice is a
      deterministic hash of (seed, key) over the sorted voices in voice_dir, so it never depends on which
      other utterances or speakers are in the dataset, and reruns give the same voices.
        level 'utt' (default): key = utterance id, a new voice for every utterance, like upstream B4 on the
                   VPC data (random voice per utterance) and like every other system in the health study.
                   The returned "utt2spk" file maps each utterance to itself.
        level 'spk': key = speaker id from the dataset's utt2spk, one voice per speaker; the voice is hashed
                   from the id without its dataset prefix (_person_of), so a person gets the same voice in
                   every task of a corpus.
      The files are rewritten on every call (cheap). Existing output wavs are NOT redone (inference skips
      them), so the pipelines check them against the mapping first: see prepare_output_dir.
    """
    official_name = dataset_name.replace('_test_tool', '') if _test_tools_enabled() else dataset_name
    official = os.path.join(mapping_dir or OFFICIAL_MAPPING_DIR, f'speaker_mapping_{official_name}.json')
    if os.path.isfile(official):
        return official, None
    if level not in ('utt', 'spk'):
        raise ValueError(f"NAC mapping_level must be 'utt' or 'spk', not {level!r}")

    utt2spk = _read_utt2spk(os.path.join(dataset_path, 'utt2spk'))
    voices = sorted(d for d in os.listdir(voice_dir) if os.path.isdir(os.path.join(voice_dir, d)))
    if not voices:
        raise FileNotFoundError(f'No Bark voice prompts found in {voice_dir}')
    os.makedirs(GENERATED_MAPPING_DIR, exist_ok=True)
    if level == 'spk':
        utt2key_file = os.path.join(dataset_path, 'utt2spk')
        keys = sorted(set(utt2spk.values()))
        person = _person_of(keys)
    else:
        utt2key_file = os.path.join(GENERATED_MAPPING_DIR, f'utt2utt_{dataset_name}')
        keys = sorted(utt2spk)
        _write_atomic(utt2key_file, lambda f: f.writelines(f'{u} {u}\n' for u in keys))
        person = lambda k: k  # noqa: E731
    mapping = {k: _voice_for_speaker(person(k), voices, seed) for k in keys}
    generated = os.path.join(GENERATED_MAPPING_DIR, f'speaker_mapping_{dataset_name}_{level}_seed{seed}.json')
    _write_atomic(generated, lambda f: json.dump(mapping, f, indent=1, sort_keys=True))
    return generated, utt2key_file


def nac_voice_mapping(dataset_name, dataset_path, model_cfg):
    """(mapping_file, utt2spk_file) to run a dataset with; the same for the CPU and the GPU pipeline.

    VPC datasets (an official mapping exists): (None, None), i.e. the upstream B4 behaviour, a random voice
    from voice_dir for every utterance (upstream never passes the official mapping files either), so B4
    baseline numbers stay comparable. Any other dataset (e.g. the health corpora): the generated mapping.
    """
    mapping_file, utt2spk_file = resolve_speaker_mapping(
        dataset_name, dataset_path, model_cfg['voice_dir'],
        mapping_dir=model_cfg.get('mapping_dir'),
        seed=model_cfg.get('mapping_seed', 0),
        level=model_cfg.get('mapping_level', 'utt'))
    if utt2spk_file is None:
        return None, None
    return mapping_file, utt2spk_file


def parse_scp_line(line):
    """(utt_id, path) of a wav.scp line, 'utt path' or the piped train-360 form 'utt flac -c -d -s path |'.
    None for an empty line."""
    parts = line.strip().split()
    if not parts:
        return None
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) == 7:
        return parts[0], parts[5]
    raise ValueError(f'Unsupported wav.scp line: {line.strip()!r}')


def output_wav_name(path):
    """Name of the anonymized file for an input file: always .wav, whatever the input format."""
    return os.path.splitext(os.path.basename(path))[0] + '.wav'


OUTPUT_STAMP = '.nac_voice_mapping.json'


def mapping_stamp(mapping_file, utt2spk_file, voice_dir):
    """What decides the proxy voices of a run; kept next to its outputs (see prepare_output_dir)."""
    if mapping_file is None:
        return {'voices': 'random per utterance', 'voice_dir': str(voice_dir)}
    h = hashlib.sha256()
    for p in (mapping_file, utt2spk_file):
        with open(p, 'rb') as f:
            h.update(f.read())
    return {'mapping_file': os.path.basename(mapping_file), 'sha256': h.hexdigest()}


def prepare_output_dir(wav_dir, stamp, force_compute=False):
    """Create wav_dir, and make sure the outputs already in it come from the same voice mapping.

    Both pipelines skip every utterance whose output wav exists, so an interrupted run resumes. Outputs of
    an earlier run with another mapping (mapping_level, mapping_seed, voice_dir) would then be kept and
    listed in wav.scp as if this run had made them. They are refused here; force_compute deletes all
    existing outputs so that everything is regenerated.
    """
    os.makedirs(wav_dir, exist_ok=True)
    stamp_file = os.path.join(os.path.dirname(os.path.normpath(wav_dir)), OUTPUT_STAMP)
    existing = [e.path for e in os.scandir(wav_dir) if e.name.endswith('.wav')]
    if existing and force_compute:
        print(f'force_compute: deleting the {len(existing)} existing outputs in {wav_dir}')
        for p in existing:
            os.remove(p)
    elif existing:
        old = None
        if os.path.isfile(stamp_file):
            with open(stamp_file) as f:
                old = json.load(f)
        if old != stamp:
            why = (f'were made with another voice mapping ({old})' if old else
                   'have no record of the voice mapping they were made with (made before this check existed)')
            raise RuntimeError(
                f'{len(existing)} outputs in {wav_dir} {why}, and resuming would keep them. Delete them, or '
                f'rerun with --force_compute true to regenerate everything. If you have checked that they '
                f"come from the current mapping, record that instead:\n  echo '{json.dumps(stamp)}' > {stamp_file}")
    _write_atomic(stamp_file, lambda f: json.dump(stamp, f))


def write_kaldi_dir(src_dir, out_dir):
    """Make out_dir (<data_dir>/<dataset><suffix>/) a Kaldi data dir like every other pipeline's output.

    The NAC pipelines only write <out_dir>/wav/<input stem>.wav; without wav.scp / utt2spk next to them,
    nothing downstream (the VPC evaluation, health/eval) finds the B4 outputs. Copies the source dir's files
    (utt2spk, spk2utt, text, utt2lang, labels.csv, ...) and writes a wav.scp that points at the anonymized
    files; utterances with no output are left out. Returns (n_listed, n_missing).
    """
    from pathlib import Path
    from utils import copy_data_dir  # repo utils: main process only, not importable in inference.py

    copy_data_dir(Path(src_dir), out_dir)  # the source wav.scp too; overwritten below
    wav_dir = os.path.join(out_dir, 'wav')
    lines, missing = [], 0
    with open(os.path.join(src_dir, 'wav.scp'), encoding='utf-8') as f:
        for ln in f:
            parsed = parse_scp_line(ln)
            if parsed is None:
                continue
            utt, src = parsed
            out = os.path.join(wav_dir, output_wav_name(src))
            if os.path.isfile(out):
                lines.append(f'{utt} {out}\n')
            else:
                missing += 1
    with open(os.path.join(out_dir, 'wav.scp'), 'w', encoding='utf-8') as f:
        f.writelines(sorted(lines))
    return len(lines), missing


class SCPPathDataset(Dataset):
    def __init__(
            self,
            scp_file: str,
            root: Union[str, None] = None,
            ds_type: str = "libri",
            voice_folder: Union[str, None] = None,
            speaker_level: bool = True,
            mapping_file: Union[str, None] = None,
            utt2spk_file: Union[str, None] = None
    ):
        """
        Literally just takes a Kaldi-format scp file (damn you Kaldi!) and returns utterance ids and paths.
        Optionally returns basename. Optionally appends root to the path.
        Don't use this with scp files that have fancy piping, it will not work.

        @param scp_file: path to scp file
        @param ds_type: Either 'libri' or 'vctk'.
        @param root: root to append to the paths read form scp. If None, will not be appended.
        @param speaker_level: whether anonymization should be done speaker level or utterance level
        @param voice_folder: where to take the proxy speakers. If None, the proxy speaker will always return None.
            This should be formatted as bark expects, i.e. each subfolder has the name of a proxy speaker, and inside
            is its .npz ot .wav prompt.
        @param mapping_file: path to a json file that contains speaker mappings. If given, voice_folder and
            speaker_level are ignored.
        """
        assert ds_type in ["libri", "vctk", "iemocap"], f"ds_type '{ds_type}' not allowed, must be either 'libri' or 'vctk' or 'iemocap'."

        self.ds_type = ds_type
        if self.ds_type == 'libri':
            self.spk_from_utt_id = lambda utt_id: utt_id.split('-')[0]
        else:  # this is for vctk (and now iemocap)
            self.spk_from_utt_id = lambda utt_id: utt_id.split('_')[0]
        if utt2spk_file:
            # take speakers from utt2spk instead of guessing them from the utterance id
            # (health-corpus ids look like 'torgosentence-F01-00000', where split('-')[0] is the corpus)
            utt2spk = _read_utt2spk(utt2spk_file)
            self.spk_from_utt_id = lambda utt_id: utt2spk[utt_id]
        self.voice_folder = voice_folder
        self.root = root

        # first get the available data
        with open(scp_file, 'r') as f:
            scp_lines = f.readlines()

        self.data = []
        for line in scp_lines:
            parsed_line = parse_scp_line(line)  # also the piped form of train-360
            if parsed_line is None:
                continue
            utt_id, path = parsed_line
            basename = os.path.basename(path)
            if root:
                path = os.path.join(root, path)

            row = (utt_id, path, basename)
            self.data.append(row)

        # done, now with the speaker mapping
        # 1. if a mapping file is given, just use that
        if mapping_file:
            print(f"Mapping file {mapping_file} given to dataset, ignoring 'voice_folder' and 'speaker_level' parameters.")
            if _test_tools_enabled():  # For testing only! (generated mappings keep their own name)
                stripped = mapping_file.replace("_test_tool", "")
                if os.path.isfile(stripped):
                    mapping_file = stripped
            with open(mapping_file) as f:
                self.speaker_mapping = json.load(f)
            self.spk_to_proxy_spk = lambda spk_id: self.speaker_mapping[spk_id]
        elif self.voice_folder:
            # 2. if a voice folder was given, use that to figure it out
            if speaker_level:
                # if anon is speaker level, speaker_mapping is a dict mapping original_spk -> proxy spk
                self.speaker_mapping = self.generate_speaker_mapping(self.voice_folder)
                self.spk_to_proxy_spk = lambda spk_id: self.speaker_mapping[spk_id]
            else:
                # if anon is utt level, speaker_mapping is just a list of proxy speakers which we randomly sample from
                # (notice that the lambda below completely ignores the spk_id input)
                self.speaker_mapping = os.listdir(self.voice_folder)
                self.spk_to_proxy_spk = lambda spk_id: random.choice(self.speaker_mapping)
        else:
            # if neither a mapping or a voice folder are given, just return fucking nothing
            self.speaker_mapping = None
            self.spk_to_proxy_spk = None

    def __getitem__(self, idx):
        """
        The proxy speaker is set to none is no voice folder is given.
        @return: data in format (utt_id, path, basename, proxy_speaker)
        """
        utt_id, path, basename = self.data[idx]
        # handle proxy speaker
        if self.spk_to_proxy_spk:
            spk_id = self.spk_from_utt_id(utt_id)
            proxy_speaker = self.spk_to_proxy_spk(spk_id)
        else:
            proxy_speaker = None

        return utt_id, path, basename, proxy_speaker

    def __len__(self):
        return len(self.data)

    def generate_speaker_mapping(self, voice_folder):
        """
        The strategy to assign the speakers is the following:
        First we randomly shuffle the proxy speakers, then we start assigning them to the real speakers.
        If the proxy speakers run out, we re-shuffle them and start over.
        This makes sure that the proxy speaker distribution is as even as possible.

        @param voice_folder: where to take the proxy speakers from.
        @return: A dict of the format {spk_id: proxy_speaker}
        """
        # get the available proxy speakers
        proxy_speakers = os.listdir(voice_folder)  # this assumes the voice folder is organized as required by bark

        # row[0] is always utt_id
        true_speakers = set(self.spk_from_utt_id(row[0]) for row in self.data)
        num_proxy_speakers = len(proxy_speakers)

        # each true speaker picks a random proxy speaker
        speaker_mapping = {}
        random.shuffle(proxy_speakers)
        i = 0
        for speaker in true_speakers:
            speaker_mapping[speaker] = proxy_speakers[i]
            i += 1
            if i == num_proxy_speakers:
                random.shuffle(proxy_speakers)
                i = 0

        return speaker_mapping

    def save_speaker_mapping(self, path):
        with open(path, 'w') as outfile:
            json.dump(self.speaker_mapping, outfile)
