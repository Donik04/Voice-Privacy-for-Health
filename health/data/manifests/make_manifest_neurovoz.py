#!/usr/bin/env python3
"""Build the manifest CSV for NeuroVoz (Castilian Spanish Parkinsonian speech; Mendes-Laureano et al.,
Scientific Data 11, 1367, 2024; Zenodo 10.5281/zenodo.10777657, restricted: request access with the DUA).

Expected release layout (folders may sit one level deeper; everything is searched recursively):
    audios/<HC|PD>_<material>_<ID>.wav       e.g. PD_A1_0034.wav, HC_PATAKA_0012.wav, PD_FREE_0034.wav
    metadata/metadata_hc.csv, metadata_pd.csv   columns include ID, Sex, Age (UPDRS / H-Y for PD)
    transcriptions/<HC|PD>_<material>_<ID>.txt  manual transcripts of the sentences (latin-1)
The file-name rule (condition = first field, patient ID = last field, material in between) and the metadata
names follow the dataset's own code (github.com/BYO-UPM/NeuroVoz_Dababase). The release itself could not be
inspected when this was written, so the script checks its assumptions and stops with a message when one
fails; every unrecognised material is listed.

Tasks written (column "task"):
    sentences  the 16 listen-and-repeat sentences (ABLANDADA ... TOMAS); prompt = manual transcript if present
    monologue  FREE (picture description)  [Franzreb et al. 2026: NV-M; sentences = NV-S]
    ddk        PATAKA
    vowel      sustained /a e i o u/ (A1 ... U3)
Speaker = condition + ID (e.g. pd0034); label 1 = PD, 0 = healthy control.

Sex: the paper says 1 = male, 0 = female, but the release code derives it from category codes, so the
script checks it against voice pitch: median F0 of each speaker's /a/ must be lower for "male" than for
"female". If not, it stops; rerun with --sex_one_is female.

Usage:
    python health/data/manifests/make_manifest_neurovoz.py <root> health/data/manifests/neurovoz.csv
"""
import argparse
import collections
import csv
import re
import sys
import unicodedata
import wave
from pathlib import Path

import numpy as np

SENTENCES = {"ABLANDADA", "ACAMPADA", "BARBAS", "BURRO", "CALLE", "CARMEN", "DIABLO", "GANGA", "MANGA",
             "PERRO", "PAN", "PATATA", "PETACA", "PIDIO", "SOMBRA", "TOMAS"}


def plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def task_of(material: str) -> str:
    m = plain(material)
    base = re.sub(r"\d+$", "", m)
    if re.fullmatch(r"[AEIOU]", base):
        return "vowel"
    if "PATAKA" in m or base in ("PA", "TA", "KA", "DDK"):
        return "ddk"
    if base.startswith("FREE") or base in ("MONOLOGO", "MONOLOGUE"):
        return "monologue"
    if base in SENTENCES:
        return "sentences"
    return ""


def find_col(cols, *names):
    low = {c.strip().lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    for n in names:
        for k, c in low.items():
            if n in k:
                return c
    return None


def read_metadata(root: Path):
    meta = {}
    for cond in ("hc", "pd"):
        files = [p for p in root.rglob("*.csv") if p.name.lower() == f"metadata_{cond}.csv"]
        if not files:
            sys.exit(f"metadata_{cond}.csv not found under {root}")
        with open(files[0], newline="", encoding="utf-8-sig", errors="replace") as f:
            rows = list(csv.DictReader(f))
        cols = rows[0].keys() if rows else []
        c_id, c_sex = find_col(cols, "id", "pac"), find_col(cols, "sex", "sexo", "gender")
        c_age = find_col(cols, "age", "edad")
        c_hy, c_updrs = find_col(cols, "h-y scale", "h-y stadium", "h-y", "hy"), find_col(cols, "updrs scale", "updrs")
        if not c_id or not c_sex:
            sys.exit(f"{files[0]}: no ID / Sex column among {list(cols)}")
        for r in rows:
            try:
                pid = int(float(r[c_id]))
            except (TypeError, ValueError):
                continue
            meta.setdefault((cond, pid), {
                "sex_raw": str(r.get(c_sex, "")).strip(), "age": str(r.get(c_age, "") or "").strip() if c_age else "",
                "hy": str(r.get(c_hy, "") or "").strip() if c_hy and cond == "pd" else "",
                "updrs": str(r.get(c_updrs, "") or "").strip() if c_updrs and cond == "pd" else ""})
        print(f"{files[0]}: {len({k for k in meta if k[0] == cond})} speakers "
              f"(ID={c_id!r}, Sex={c_sex!r}, Age={c_age!r})")
    return meta


def sex_of(raw: str, one_is: str) -> str:
    v = plain(raw)
    if v in ("1", "10"):  # "1" or "1.0"
        return "m" if one_is == "male" else "f"
    if v in ("0", "00"):
        return "f" if one_is == "male" else "m"
    if v in ("M", "MALE", "H", "HOMBRE", "V", "VARON", "MASCULINO"):
        return "m"
    if v in ("F", "FEMALE", "W", "MUJER", "FEMENINO"):
        return "f"
    return ""


def median_f0(path: Path) -> float:
    """Median F0 (Hz) of a sustained vowel by short-time autocorrelation; nan if unvoiced/unreadable."""
    try:
        with wave.open(str(path)) as w:
            sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(n)
    except Exception:
        return float("nan")
    if sw != 2:
        return float("nan")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, ch).mean(axis=1) / 32768.0
    win, hop = int(0.04 * sr), int(0.01 * sr)
    lo, hi = int(sr / 400), int(sr / 60)
    f0s = []
    thr = 0.1 * np.abs(x).max() if x.size else 0
    for s in range(0, len(x) - win, hop):
        fr = x[s:s + win] - x[s:s + win].mean()
        if np.abs(fr).max() < thr:
            continue
        ac = np.correlate(fr, fr, mode="full")[win - 1:]
        if ac[0] <= 0:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.5:
            f0s.append(sr / lag)
    return float(np.median(f0s)) if len(f0s) >= 5 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sex_one_is", choices=("male", "female"), default="male",
                    help="meaning of Sex == 1 in the metadata (paper: male)")
    ap.add_argument("--skip_sex_check", action="store_true")
    args = ap.parse_args()

    meta = read_metadata(args.root)
    txt = {p.stem.lower(): p for p in args.root.rglob("*.txt") if "transcri" in str(p.parent).lower()}
    wavs = sorted(p for p in args.root.rglob("*") if p.suffix.lower() == ".wav")
    if not wavs:
        sys.exit(f"no .wav files under {args.root}")

    rows, unknown, bad_name, no_meta = [], collections.Counter(), [], set()
    for w in wavs:
        parts = w.stem.split("_")
        if len(parts) < 3 or parts[0].upper() not in ("HC", "PD") or not parts[-1].isdigit():
            bad_name.append(w)
            continue
        cond, pid, material = parts[0].lower(), int(parts[-1]), "_".join(parts[1:-1])
        task = task_of(material)
        if not task:
            unknown[material] += 1
            continue
        m = meta.get((cond, pid))
        if m is None:
            no_meta.add(f"{cond}{pid:04d}")
            continue
        prompt = ""
        if task == "sentences" and w.stem.lower() in txt:
            prompt = " ".join(txt[w.stem.lower()].read_text(encoding="latin-1").split())
        rows.append({"path": str(w.resolve()), "speaker": f"{cond}{pid:04d}", "label": "1" if cond == "pd" else "0",
                     "sex_raw": m["sex_raw"], "lang": "es", "task": task, "prompt": prompt,
                     "material": plain(material), "age": m["age"], "hy": m["hy"], "updrs": m["updrs"]})

    for w in bad_name[:10]:
        print(f"[skip] unexpected file name: {w.relative_to(args.root)}", file=sys.stderr)
    if bad_name:
        print(f"[skip] {len(bad_name)} files not named <HC|PD>_<material>_<ID>.wav", file=sys.stderr)
    for mat, n in unknown.most_common():
        print(f"[skip] unrecognised material {mat!r}: {n} files (add it to task_of() if it is needed)",
              file=sys.stderr)
    if no_meta:
        print(f"[skip] {len(no_meta)} speakers without a metadata row: {sorted(no_meta)[:15]}", file=sys.stderr)
    if not rows:
        sys.exit("no usable recordings")

    for r in rows:
        r["gender"] = sex_of(r.pop("sex_raw"), args.sex_one_is)
    no_sex = sorted({r["speaker"] for r in rows if not r["gender"]})
    if no_sex:
        print(f"[skip] {len(no_sex)} speakers with no sex in the metadata (needed for target selection and "
              f"same-gender ASV trials): {no_sex}", file=sys.stderr)
        rows = [r for r in rows if r["gender"]]

    if not args.skip_sex_check:
        f0 = collections.defaultdict(list)
        done = set()
        for r in rows:
            if r["task"] == "vowel" and r["material"].startswith("A") and r["speaker"] not in done:
                v = median_f0(Path(r["path"]))
                if np.isfinite(v):
                    f0[r["gender"]].append(v)
                    done.add(r["speaker"])
        if f0["m"] and f0["f"]:
            fm, ff = float(np.median(f0["m"])), float(np.median(f0["f"]))
            print(f"sex check: median F0 of /a/  male {fm:.0f} Hz ({len(f0['m'])} spk), "
                  f"female {ff:.0f} Hz ({len(f0['f'])} spk)")
            if fm >= ff:
                sys.exit(f"STOP: 'male' speakers have the higher pitch, so Sex == 1 probably means "
                         f"{'female' if args.sex_one_is == 'male' else 'male'}. Rerun with "
                         f"--sex_one_is {'female' if args.sex_one_is == 'male' else 'male'}.")
        else:
            print("sex check skipped: no /a/ recordings of both sexes", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["path", "speaker", "label", "gender", "lang", "task", "prompt", "material", "age", "hy", "updrs"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    spk = {(r["speaker"], r["label"], r["gender"]) for r in rows}
    print(f"{args.out}: {len(rows)} files, {len(spk)} speakers "
          f"({sum(l == '1' for _, l, _ in spk)} PD; {sum(g == 'f' for _, _, g in spk)} female)")
    for task in ("sentences", "monologue", "ddk", "vowel"):
        t = [r for r in rows if r["task"] == task]
        print(f"  {task:9s} {len(t):5d} files, {len({r['speaker'] for r in t}):3d} speakers"
              + (f", {sum(bool(r['prompt']) for r in t)} with a manual transcript" if task == "sentences" else ""))


if __name__ == "__main__":
    main()
