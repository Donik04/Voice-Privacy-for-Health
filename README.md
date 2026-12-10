# Measuring Health Leakage after Speaker Anonymization

Doniyor Erkinov and Ngoc Audrey Tran. STATS 402 Interdisciplinary Data Analysis, Duke Kunshan University, Fall 2026.

## Project description

Speech can identify the speaker and it can also reveal their health. A hospital that wants to share recordings
for research may want to remove the first kind of information and control the second. Speaker anonymization
is designed for the first goal only. This project measures how much health information is still inferable
after standard speaker anonymization, and how the answer depends on what the attacker trained on.

We run seven anonymization baselines of the [VoicePrivacy Challenge 2026](https://www.voiceprivacychallenge.org/)
(VPC) on two clinical corpora and score every output on three separate outcomes.

| Outcome | Question | Measured by |
|---|---|---|
| Identity | Can a verifier still link a recording to its speaker? | VPC ASV model (WavLM + ECAPA-TDNN), EER for original, lazy, informed and semi-informed attackers, linkability (min Cllr, D↔sys) |
| Utility | Do the words and the clinical acoustic markers survive? | Whisper-large-v3 WER, Praat/eGeMAPS marker agreement (CCC) and group effect retention, vowel identity accuracy |
| Health inference | Can a classifier still separate patients from controls? | Speaker-level AUROC of eGeMAPS, WavLM and transcript classifiers, compared with recording-condition and timing controls |

**Corpora.** The Saarbrücken Voice Database (SVD, German voice disorders vs. controls, fixed phrase and
sustained vowels) and TORGO (English dysarthria vs. controls, words and sentences). Neither corpus is
included in this repository. Both are public and the download scripts are in [health/data/download/](health/data/download/).

**Systems.** B2 McAdams (plus a fixed-alpha sweep from 0.5 to 0.9), B3 STTTS, B4 NAC, B5 ASR-BN, BM1 SSL-SAS,
BM2 and BM3 (Whisper transcript to multilingual TTS). A kNN-VC system and its resynthesis-only control are
also implemented as an additional pipeline.

**Main findings.** On SVD phrases, patient-control AUROC falls from 0.913 on the original recordings to 0.499
after BM3. On TORGO sentences it stays at 0.918 after BM3, and the recognized transcripts alone reach 0.961.
Mild McAdams warping keeps more words and markers but also keeps most of the patient-control signal. The
verifier is already close to chance on original SVD phrases (48.72% EER), so identity, utility and health
inference have to be measured separately. The full analysis is in the final report.

## Repository structure

The repository is a fork of the official VPC 2026 recipe. Everything written for this project is in
[health/](health/). The other folders are the challenge code, which the project calls without changes
to the model settings.

```
.
├── README.md                    this file
├── health/                      the health study (all project code)
│   ├── README.md                detailed reference: every step, script, option and output
│   ├── requirements.txt         extra Python packages on top of the VPC environment
│   ├── setup/                   install the anonymizers and models, cache settings, install checks
│   │   └── offline/             only for clusters without internet: laptop-side bundles and proxy
│   ├── data/                    corpus download, manifests, 16 kHz data dirs, analysis subsets
│   │   ├── download/            download_torgo.sh, download_saarbruecken.sh
│   │   └── manifests/           one manifest builder per corpus
│   ├── anonymize/               configs per (system, dataset), Slurm submission, kNN-VC pipeline setup
│   │   ├── configs/             templates for the non-VPC systems (kNN-VC, resynthesis control)
│   │   └── knnvc/               kNN-VC install and target-speaker pool
│   ├── eval/                    the evaluators and the summary tables
│   └── tools/                   Slurm job submission, status reports, cluster code sync
├── anonymization/               VPC anonymization pipelines and modules (+ knnvc pipeline added here)
├── evaluation/                  VPC evaluation models (ASV, ASR, SER), used by health/eval
├── configs/                     official VPC configs (track1, track2), the base of every health config
├── run_anonymization.py         VPC entry point that runs one anonymization config
├── run_evaluation.py            VPC challenge evaluation (not used by the health study)
├── 00_install.sh                creates the Python environment (micromamba, Python 3.11, PyTorch 2.8, CUDA 12.8)
├── 01_download_data_model_*.sh  VPC challenge downloads (data + models, only the ASV model is needed here)
├── 02_run_track*.sh             the challenge's own run scripts (not used by the health study)
├── requirements.txt             Python packages of the VPC environment
├── scripts/, utils/             VPC helper scripts
├── results/                     VPC reference results of the baselines on the challenge data
└── docs/VPC2026_README.md       the original VPC 2026 README
```

Generated folders are not tracked: `data/` (Kaldi-style data dirs and anonymized audio), `exp/` (models and
evaluator caches), `configs/health/` (generated configs), `results/health_eval/` (one folder per evaluation
run), `health/logs/` (Slurm logs) and `venv/`.

## Requirements

* Linux with Bash. The study ran on the DKU cluster (DKUCC) under Slurm, but every step also runs without Slurm.
* An NVIDIA GPU for the neural anonymizers and the evaluators. We used L20 (48 GB) and TITAN RTX (24 GB) GPUs.
  B2 McAdams, the output checks and the marker extraction run on CPU.
* About 30 GB of free disk for the two corpora and their 16 kHz copies, plus space for the environment, the
  models and the anonymized copies.
* Software, all installed by the scripts below: Python 3.11, PyTorch 2.8.0 with CUDA 12.8, the packages in
  [requirements.txt](requirements.txt), and two extra packages in [health/requirements.txt](health/requirements.txt)
  (Parselmouth for Praat measures, openSMILE for eGeMAPS). The recorded run used scikit-learn 1.7.1,
  openSMILE 2.6.0 and Parselmouth 0.4.7.

## Setup

All commands run from the repository root.

```bash
git clone https://github.com/Donik04/Voice-Privacy-for-Health.git
cd Voice-Privacy-for-Health

./00_install.sh                                   # Python environment in ./venv, writes env.sh
source env.sh
source health/setup/cache_env.sh                  # keep model caches inside the repo
bash health/setup/install_all_anonymizers.sh      # install every anonymization pipeline and its models

# ASV model of the VPC evaluation (the asv_ssl block of 01_download_data_model_track2.sh)
mkdir -p exp && wget -O exp/.asv_ssl.zip https://duke.app.box.com/shared/static/wo07rwi5xcgam1v6qlzfnzb536rqug14
(cd exp && unzip .asv_ssl.zip)

bash health/eval/install_eval_deps.sh             # Parselmouth + openSMILE, checks the evaluation models
bash health/setup/check_installs.sh               # read-only report of what is installed
```

The challenge scripts `01_download_data_model_track*.sh` would also download the VPC challenge corpora
(LibriSpeech, MLS, IEMOCAP), which the health study does not use. That is why only the ASV model is fetched
here. Whisper-large-v3 for the WER evaluation is installed with the BM2/BM3 pipeline.

`health/setup/cache_env.sh` sets `NEW_INSTALL_TRIGGER=no`. Keep it sourced whenever you run an `install.sh`
by hand, because the VPC installers otherwise delete and re-download their models whenever an installer
file changes.

If the compute nodes have no internet, follow the offline route in [health/README.md](health/README.md)
(bundles built on a laptop with [health/setup/offline/](health/setup/offline/)).

## How to run

The pipeline has three stages. Each stage skips work that is already done, so every command is safe to rerun.

### 1. Data

```bash
bash health/data/download/download_torgo.sh datasets/corpora/TORGO
bash health/data/download/download_saarbruecken.sh datasets/corpora/Saarbruecken

python health/data/manifests/make_manifest_torgo.py datasets/corpora/TORGO health/data/manifests/torgo.csv
python health/data/prepare_corpus.py --manifest health/data/manifests/torgo.csv \
       --name torgo_sentence --task sentence --wav_out datasets/wav16k/torgo_sentence
# (same for torgo_word, and for saarb_phrase / saarb_vowel with make_manifest_saarbruecken.py)

python health/data/annotate_labels.py saarb_phrase torgo_sentence   # analysis columns + subset lists
```

`prepare_corpus.py` writes 16 kHz mono copies and a VPC data dir `data/<dataset>/` (`wav.scp`, `utt2spk`,
`spk2gender`, `labels.csv`). `annotate_labels.py` adds speaker units, exclusion reasons and the
age/sex-matched (SVD) and shared-prompt (TORGO) subsets in `data/<dataset>/subsets/`.

### 2. Anonymization

The one-command route on a Slurm cluster runs the installer, the data stage, the configs and the submission:

```bash
bash health/anonymize/run_all.sh                       # DRY=1 prints the sbatch commands instead
```

Step by step, or without Slurm:

```bash
python health/anonymize/make_configs.py torgo_sentence saarb_phrase     # -> configs/health/<system>__<dataset>.yaml
python run_anonymization.py --config configs/health/BM1__torgo_sentence.yaml   # one system, one dataset
bash health/anonymize/submit_all.sh                    # or: one Slurm job per config
```

Each run writes `data/<dataset>_<system>/` with the same utterance ids as the original, so
`data/<dataset>/labels.csv` joins directly onto the anonymized audio. The generated configs change only the
dataset list (and alpha for the McAdams sweep). Every model setting stays as the challenge ships it.

### 3. Evaluation

```bash
bash health/eval/prepare_eval.sh                          # once: dirs, packages, plan of what will be scored
bash health/eval/run_eval.sh                              # every dataset and system, inside a GPU session
bash health/eval/run_eval.sh torgo_sentence saarb_phrase  # some datasets
STEPS="checks markers" SYSTEMS="BM1 mcadams" bash health/eval/run_eval.sh   # some evaluators / systems

# Slurm (records the run in results/health_eval/<date>_<job>/):
bash health/tools/submit_gpu.sh health/eval/eval.sbatch

# Main analysis subsets (age/sex-matched SVD speakers, shared TORGO prompts):
UTT_LIST="data/saarb_phrase/subsets/matched.txt data/torgo_sentence/subsets/shared.txt" \
  UTT_TAG=main bash health/eval/run_eval.sh saarb_phrase torgo_sentence
```

`run_eval.sh` runs output checks, acoustic markers, WER, health classification, vowel identity, ASV and the
summary tables in that order. Supplementary analyses run on the cached features:

```bash
python health/eval/demographic_attack.py torgo_sentence saarb_phrase   # sex and age inference
sbatch health/eval/linkability.sbatch                                  # min Cllr and D<->sys from saved ASV scores
python health/eval/status_table.py                                     # which (dataset, system) pairs are scored
```

### Outputs

| File | Content |
|---|---|
| `exp/health_eval/summary.md`, `summary.csv` | one privacy-utility row per (dataset, system) |
| `exp/health_eval/privacy_utility.md` | headline table: EER per attacker with CIs, health AUROC, WER |
| `exp/health_eval/<evaluator>/<dataset>/` | per-evaluator results (`asv`, `diagnosis`, `markers`, `wer`, `vowel`, `checks`) |
| `exp/health_eval/demographics/`, `asv/_linkability/` | supplementary attacks |
| `results/health_eval/<date>_<job>/` | archived copy of one evaluation job with its settings, package versions and code commit |

[health/README.md](health/README.md) documents every evaluator, its options and its output columns.

## Configuration

* `configs/track1/*.yaml`, `configs/track2/*.yaml`: the official system configs that `make_configs.py` copies.
* `health/anonymize/configs/anon_knnvc.yaml`, `anon_resynth.yaml`: templates for the two non-VPC systems.
* Environment variables control the scripts. The main ones are `STEPS`, `SYSTEMS`, `UTT_LIST`/`UTT_TAG` and
  `DIAG_ARGS`/`ASV_ARGS` for `run_eval.sh`, `GPU_PART`/`GPU_QOS` for the Slurm scripts, and `DATA_DIR`,
  `SKIP_SAARBRUECKEN` and `DRY` for `run_all.sh`. Every script lists its variables in its header comment,
  and every Python script prints its options with `--help`.

## Known issues and limitations

* **Corpus access.** The corpora are not redistributed. SVD and TORGO are public. The Italian PVS, NeuroVoz and
  Androids builders are included, but those corpora were not part of the reported results and the NeuroVoz
  builder was written from the dataset paper without access to the release.
* **Small TORGO sample.** TORGO has 15 speakers (8 patients, 7 controls), so its speaker-level AUROCs have wide
  intervals. Use leave-one-speaker-out folds there (`DIAG_ARGS="--folds 0"`).
* **Confounds.** SVD patients are older than the controls, so health and age are entangled unless the
  matched subset is used. TORGO patients and controls differ in recording conditions and prompt sets, which
  is why the classifiers are compared with channel, timing and transcript controls.
* **Weak verifier on short items.** On SVD phrases the VPC ASV model is near chance even on original speech,
  so an EER near 50% after anonymization does not show that the anonymizer added privacy there. `health/eval/asv_sanity.py` checks
  whether a near-chance EER is a bug or a property of the corpus.
* **Language.** B3, B4 and B5 are trained on English. Their German results are reported with that caveat, and
  B3 runs on TORGO only.
* **B4 audio warnings.** The output checks flag some B4 (NAC) files on every task. `check_outputs.py` lists them.
* **Cluster specifics.** The Slurm defaults (`course_stats402`, `qos_course_stats402`) are those of the DKU
  course partition. Set `GPU_PART` and `GPU_QOS` for another cluster.
* **kNN-VC targets are English.** The kNN-VC target pool is built from LibriSpeech dev-clean, so German speech
  is converted towards English voices. `make_target_pool.py --kaldi DIR:LANG` adds same-language targets.

## Acknowledgements and license

The anonymization systems, the ASV and ASR models and the base recipe come from the
[VoicePrivacy Challenge 2026](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026)
(original README in [docs/VPC2026_README.md](docs/VPC2026_README.md)). kNN-VC is from Baas et al. (2023).
The code is distributed under the license in [LICENSE](LICENSE).
