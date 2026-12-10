#!/usr/bin/env python3
"""Generate one anonymization config per (system, dataset) from the official VPC 2026 configs.

Only the dataset list, the anon_level_* lists and (for the McAdams sweep) the suffix and
coefficients are changed; every model setting stays exactly as the challenge ships it.
knnvc and resynth (not VPC systems) come from the templates in health/anonymize/configs/.

Run from the VPC repo root:
    python health/anonymize/make_configs.py androids_reading androids_interview italianpd
    python health/anonymize/make_configs.py --systems mcadams BM1 androids_reading      # subset
Output: configs/health/<system>__<dataset>.yaml
"""
import argparse
import re
import sys
from pathlib import Path

# system -> (official template, language note)
SYSTEMS = {
    "mcadams": ("configs/track1/anon_mcadams.yaml", "B2, signal processing, CPU, language-independent"),
    "BM1": ("configs/track2/anon_BM1.yaml", "SSL-SAS (kNN over SSL features), language-independent"),
    "BM2": ("configs/track2/anon_BM2.yaml", "Whisper-large-v3 -> text -> multilingual ToucanTTS, GAN speaker; keeps the "
            "original phone durations, pitch/energy per phone mean-normalized and scaled by random 60-140%"),
    "BM3": ("configs/track2/anon_BM3.yaml", "as BM2 but pitch, energy and durations are predicted from the text: "
            "transcript-only cascade (RQ2)"),
    "B4": ("configs/track1/anon_nac.yaml", "NAC language model (Bark/EnCodec); English-centred"),
    "B5": ("configs/track1/anon_asrbn.yaml", "ASR bottleneck + HiFi-GAN; English-trained ASR"),
    "B3": ("configs/track1/anon_sttts.yaml", "English phone ASR + English TTS; English data only"),
    # not VPC baselines: the anonymizer of Franzreb et al. 2026 and the vocoder-only control
    "knnvc": ("health/anonymize/configs/anon_knnvc.yaml", "kNN-VC: WavLM-Large layer 6, k=4 matching against a same-gender "
              "target speaker per utterance, prematched HiFi-GAN"),
    "resynth": ("health/anonymize/configs/anon_resynth.yaml", "resynthesis-only control: the speaker's own WavLM features "
                "through kNN-VC's HiFi-GAN, no conversion"),
}
DEFAULT_SYSTEMS = ["mcadams", "BM1", "BM2", "BM3", "B3", "B4", "B5", "knnvc", "resynth"]
ENGLISH_ONLY = {"B3"}  # skipped for non-English datasets unless --force_english_only
MCADAMS_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9]
MCADAMS_NJ = 8  # worker processes; keep equal to --cpus-per-task in health/anonymize/anon.sbatch


def set_datasets(text: str, names) -> str:
    block = "datasets:\n" + "".join(f"  - name: {n}\n    data: {n}\n" for n in names) + "\n"
    new, n = re.subn(r"(?ms)^datasets:\n.*?(?=^\S)", block, text, count=1)
    if n != 1:
        raise ValueError("could not find the top-level 'datasets:' block")
    return new


def set_anon_levels(text: str, names) -> str:
    # Replace every non-empty, uncommented  anon_level_xxx: [ ... ]  list (may span lines).
    lst = "[" + ", ".join(names) + "]"
    # Some pipelines (B4/NAC) have no anon_level setting at all; then nothing changes.
    return re.sub(r"(?m)^(\s*anon_level_\w+:\s*)\[[^\]]+\]", lambda m: m.group(1) + lst, text)


def mcadams_fixed(text: str, alpha: float) -> str:
    tag = f"_mcadams_a{int(round(alpha * 100)):02d}"
    text = re.sub(r"(?m)^anon_suffix:.*$", f"anon_suffix: {tag}", text, count=1)
    text = re.sub(r"(?m)^(\s*mc_coeff_min:).*$", rf"\g<1> {alpha}", text, count=1)
    text = re.sub(r"(?m)^(\s*mc_coeff_max:).*$", rf"\g<1> {alpha}", text, count=1)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="names of data/<name> dirs made by prepare_corpus.py")
    ap.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS, choices=list(SYSTEMS))
    ap.add_argument("--no_sweep", action="store_true", help="skip the fixed-alpha McAdams configs")
    ap.add_argument("--out", default="configs/health")
    ap.add_argument("--force_english_only", action="store_true",
                    help="also make B3 configs for non-English datasets")
    args = ap.parse_args()

    langs = {}
    for d in args.datasets:
        if not (Path("data") / d / "wav.scp").exists():
            print(f"WARNING: data/{d}/wav.scp not found (run prepare_corpus.py first)", file=sys.stderr)
        u2l = Path("data") / d / "utt2lang"
        langs[d] = ({ln.split()[1] for ln in u2l.read_text(encoding="utf-8").splitlines() if ln.strip()}
                    if u2l.exists() else set())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for sysname in args.systems:
        template, note = SYSTEMS[sysname]
        base = Path(template).read_text(encoding="utf-8")
        for d in args.datasets:
            if sysname in ENGLISH_ONLY and langs[d] != {"en"} and not args.force_english_only:
                print(f"skip {sysname} for {d} (languages {sorted(langs[d]) or 'unknown'}; English-only system)")
                continue
            text = set_anon_levels(set_datasets(base, [d]), [d])
            # Precomputed features exist only for LibriSpeech; never fetch them for our corpora (B3).
            text = re.sub(r"(?m)^download_precomputed_intermediate_repr:.*$",
                          "download_precomputed_intermediate_repr: false", text)
            if sysname == "mcadams":
                # Without nj, McAdams starts one process per core of the whole node (cpu_count), not per
                # core Slurm gave the job: hundreds of processes on 8 cores, "thread creation failed".
                text = re.sub(r"(?m)^modules:\s*$", f"modules:\n  nj: {MCADAMS_NJ}", text, count=1)
            variants = [(sysname, text)]
            if sysname == "mcadams" and not args.no_sweep:
                variants += [(f"mcadams_a{int(round(a * 100)):02d}", mcadams_fixed(text, a)) for a in MCADAMS_SWEEP]
            for vname, vtext in variants:
                p = out / f"{vname}__{d}.yaml"
                p.write_text(f"# generated by health/anonymize/make_configs.py from {template}\n# {note}\n" + vtext,
                             encoding="utf-8")
                written.append(p)

    try:  # validate with the same YAML loader the pipeline uses
        from hyperpyyaml import load_hyperpyyaml
        for p in written:
            with open(p) as f:
                cfg = load_hyperpyyaml(f, None)
            assert cfg["datasets"], p
    except ImportError:
        print("(hyperpyyaml not importable here; run `source env.sh` first to validate)", file=sys.stderr)
    print(f"wrote {len(written)} configs to {out}/")
    for p in written:
        print("  ", p)


if __name__ == "__main__":
    main()
