# Running the VPC 2026 anonymizers on the health corpora

All commands run from the VPC repo root (`~/STATS-402/Voice-Privacy-Challenge-2026`) after `./00_install.sh`.

| Step | Where | Command |
|---|---|---|
| 1. Install all pipelines + models | login node | `bash health/install_all_anonymizers.sh` |
| 1b. Download TORGO (English) | login node | `bash health/download/download_torgo.sh <scratch>/corpora/TORGO` |
| 2. Build a manifest | login node | `python health/manifests/make_manifest_androids.py <corpus_dir> health/manifests/androids.csv`<br>`python health/manifests/make_manifest_torgo.py <scratch>/corpora/TORGO health/manifests/torgo.csv`<br>`python health/manifests/make_manifest_ipvs.py datasets/corpora/Italian-PVS health/manifests/ipvs.csv` (add `--with_young` for the young controls)<br>`python health/manifests/make_manifest_neurovoz.py datasets/corpora/NeuroVoz health/manifests/neurovoz.csv` |
| 3. 16 kHz copies + data dir | login node / CPU job | `python health/prepare_corpus.py --manifest health/manifests/androids.csv --name androids_reading --task reading --wav_out <scratch>/wav16k/androids` (refuses to rebuild an existing dir: anonymized outputs are keyed by its utterance ids) |
| 3b. Analysis columns + subsets | login node | `python health/annotate_labels.py saarb_phrase torgo_sentence`: adds `unit`, `in_analysis`, `exclude_reason` (+ Saarbrücken `adult`, `matched`; TORGO `item_kind`, `prompt_key`, `prompt_shared`) to `data/<ds>/labels.csv` and writes `data/<ds>/subsets/*.txt`; never changes ids or audio. Safe to rerun, also on dirs that already have anonymized outputs |
| 4. Configs | login node | `python health/make_configs.py androids_reading androids_interview` |
| 5. Pre-fetch lazy models (only if compute nodes lack internet) | login node | `bash health/warmup.sh androids_reading` |
| 6. Submit | login node | `bash health/submit_all.sh` (course_stats402 + qos_course_stats402 by default) |

Output: `data/<dataset><suffix>/` (e.g. `data/androids_reading_BM1/`), same utterance ids as the input,
so `data/<dataset>/labels.csv` joins directly onto the anonymized audio.

Systems (configs are the official ones; only datasets/levels change):

| Name | VPC id | Fits it/es/de? |
|---|---|---|
| `mcadams`, `mcadams_a50..a90` | B2 (+ fixed-alpha sweep) | yes (signal processing, CPU) |
| `BM1` | SSL-SAS | yes (language-independent) |
| `BM2` | Whisper-large-v3 -> text -> multilingual ToucanTTS; keeps the original phone durations (speech rate, pauses), pitch/energy per phone mean-normalized and randomly scaled 60-140% | yes |
| `BM3` | as BM2, but pitch, energy and durations are predicted from the text | yes; transcript-only cascade for RQ2 |
| `B4` | NAC; one Bark voice per utterance like every other system (`mapping_level: spk` in `modules.model` for one per speaker) | English-centred, report with caveat |
| `B5` | ASR-BN + HiFi-GAN | English ASR, report with caveat |
| `B3` | English STTTS | English datasets only (TORGO); skipped automatically for it/es/de |

On TORGO, B3/B4/B5 run in their own language, which makes TORGO the in-language reference for them.

Not VPC baselines (pipeline `knnvc`, templates in `health/configs/`):

| Name | What | Fits it/es/de? |
|---|---|---|
| `knnvc` | kNN-VC (Baas et al. 2023, the system of Franzreb et al. [10]): WavLM-Large layer 6, each frame replaced by the mean of its 4 nearest frames of a same-gender target speaker (new target per utterance, hashed from the utterance id), prematched HiFi-GAN | targets are English (LibriSpeech dev-clean, 20 F / 20 M, ~8 min each); same-language targets can be added with `make_target_pool.py --kaldi DIR:LANG` |
| `resynth` | resynthesis-only control: the speaker's own WavLM features through the same HiFi-GAN, no conversion ([10]'s kNN-VCr) | yes |

Both rescale each output to the RMS of its input (`loudness: source`), so loudness differences between
groups (hypophonia) are not removed by post-processing; `loudness: -16` gives the kNN-VC demo's LUFS norm.
Install on the cluster (no pip installs): laptop `bash health/tools/build_knnvc_bundle.sh`, upload
`uploads/offline_knnvc`, then `bash health/knnvc/apply_knnvc_bundle.sh offline_knnvc` (code to
`third_party/knn-vc`, checkpoints to `exp/knnvc_models`, target pool to `exp/knnvc_targets/pool.csv`).
`run_all.sh` adds both systems once that is done.

## Evaluation (after the anonymization jobs finish)

| Step | Where | Command |
|---|---|---|
| 1. Dirs + extra packages (parselmouth, openSMILE) + plan | login node, once | `bash health/eval/prepare_eval.sh` |
| 2. All evaluators, all datasets | GPU job | `sbatch -p course_stats402 --qos=qos_course_stats402 --gres=gpu:1 health/eval/eval.sbatch` |
| 3. Results of that job | | `results/health_eval/<date>_<job>/` (`latest` = newest): `summary.md`, `run_info.txt`, `run.log`, `tables/` |
| (or) quick output check only | login node | `python health/eval/check_outputs.py torgo_sentence` |

`run_eval.sh` runs, in this order (WER before diagnosis, because the transcript attacker reads its transcripts) (each script also runs on its own, `--help` lists the options):

| # | Script | Measures | Output `exp/health_eval/...` |
|---|---|---|---|
| 5 | `check_outputs.py` | counts, missing/unreadable/silent/clipped files, sample rate, duration ratio, utt2spk; stops the run on FAIL | `checks/<ds>/summary.csv, problems.csv` |
| 3 | `eval_markers.py` | Praat F0, jitter, shimmer, HNR, CPPS, F1-F3, speech/articulation rate, pauses + eGeMAPS subset; CCC orig vs anon, Hedges' g patients vs controls, delta_g and retention, all with speaker-bootstrap CIs; retention only interpreted where the original shows an effect (`effect_ok`, `retention_class`); McAdams alpha-sweep trend test. `--from_values` recomputes the statistics without audio | `markers/<ds>/agreement.csv, values.csv, sweep.csv` |
| 4 | `eval_wer.py` | Whisper-large-v3 via the VPC ASR evaluator, language from utt2lang; WER/CER vs prompt, or vs the original's transcript when there is no prompt; per diagnosis group; speaker-bootstrap CIs, paired WER change vs orig, word accuracy for single-word items. `--rescore` recomputes the summary from `per_utt.csv` | `wer/<ds>/summary.csv, per_utt.csv` |
| 2 | `eval_diagnosis.py` | Attackers: eGeMAPS, WavLM-Large, trivial recording-condition features (duration, silence, pauses, level, noise floor, clipping, native sample rate, non-speech spectrum) and its `trivial_channel` / `trivial_timing` halves, `egemaps+trivial_channel`, and a transcript attacker (TF-IDF of the Whisper transcripts from `eval_wer.py`), each -> logistic regression, speaker-grouped CV. Speaker AUC for orig, mismatched (A1: orig->anon), matched (A2: anon->anon), pooled (A3: trained on all anonymizers) and pooled_loo (A3 with the test system held out); paired bootstrap CIs of the AUC drop and of HLR (only where AUC_orig >= 0.70); paired AUC contrasts of each attacker vs the recording-condition floor | `diagnosis/<ds>/summary.csv, predictions.csv, contrasts.csv` |
| 6 | `eval_vowel.py` | Sustained vowels only (no WER possible): vowel-identity classifier on raw formants, session-normalized formants and WavLM; orig / mismatched / matched accuracy with speaker-bootstrap CIs | `vowel/<ds>/summary.csv, predictions.csv` |
| 1 | `eval_asv.py` | VPC ASV model (ECAPA + WavLM, `exp/asv_ssl`), per-corpus trial lists, EER for OO / OA / AA, overall and per group; `--enroll_mode concat` enrolls on the speaker's audio joined into one signal (`ASV_CONCAT=1` in `run_eval.sh`) | `asv/<ds>[__concat]/results.csv, trials` |
| - | `asv_sanity.py` | Run first (own job, `asv_sanity.sbatch`, not while an eval job runs): id-vector mapping of the embedding cache, OO EER on the VPC LibriSpeech trials, split-half EER, mean vs concat enrollment. Says whether a near-chance OO EER is a bug or the corpus | `asv/_sanity/report.txt, sanity.csv` |
| - | `summarize.py` | one privacy-utility row per (dataset, system) | `summary.csv, summary.md` |

Systems are found automatically as `data/<ds>_*/` dirs sharing utterance ids with `data/<ds>/`.
ASV trials are built inside each dataset (speakers with >= 2 utterances); `androids_reading` and
`saarb_phrase` (one recording per speaker) are enrolled from `androids_interview` / `saarb_vowel`;
`ipvs_phrases` and `ipvs_words` from `ipvs_reading`; `neurovoz_monologue` from `neurovoz_sentences`.

NeuroVoz (restricted Zenodo record 10777657: request access with the DUA, unzip to
`datasets/corpora/NeuroVoz`, upload with `bash health/tools/upload_corpora.sh NeuroVoz`): datasets
`neurovoz_sentences` (16 listen-and-repeat sentences, Franzreb's NV-S) and `neurovoz_monologue` (FREE, NV-M)
get every system, `neurovoz_ddk` (PATAKA) and `neurovoz_vowel` the signal-level ones. The manifest builder
was written from the dataset's paper and code, not from the release itself: it stops with a message when the
layout differs, lists unrecognised task codes, and checks the Sex coding against voice pitch (rerun with
`--sex_one_is female`, or `NEUROVOZ_ARGS=...` for `run_all.sh`, if it says so).

Italian PVS (`run_all.sh` picks it up from `datasets/corpora/Italian-PVS`, or set `IPVS_DIR`): datasets
`ipvs_reading` (B1/B2), `ipvs_phrases` (FB1), `ipvs_words` (PR1) get every system; `ipvs_ddk` (D1/D2) and
`ipvs_vowel` get the signal-level ones. Default is PD (25 speakers) vs elderly controls (22); `IPVS_YOUNG=1`
adds the 15 young controls. Three patients recorded in two PD folders are merged into one speaker each, and
10 patients were recorded at 44.1 kHz (everyone else 16 kHz, column `orig_sr` in `labels.csv`): a channel
difference the trivial-feature baseline has to rule out.
Useful variables: `STEPS="checks markers"`, `SYSTEMS="BM1 mcadams"`, `DIAG_ARGS="--folds 0"` (leave-one-speaker-out, for TORGO's 15 speakers).
The pooled attacker leaves out the McAdams fixed-alpha sweep and any system whose name contains `resynth`, `vocoder` or `control` (`DIAG_ARGS="--pool_exclude REGEX"` or `--pool_systems A B C` to change; `--pool none` to skip). Name the resynthesis control so it matches, e.g. `data/<ds>_resynth/`.
