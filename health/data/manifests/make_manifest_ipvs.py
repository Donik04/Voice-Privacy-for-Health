#!/usr/bin/env python3
"""Build the manifest CSV for the Italian Parkinson's Voice and Speech corpus (IEEE DataPort,
Dimauro et al.). Only the standard library is used (the .xlsx tables are read with zipfile).

Layout of the download (one folder per speaker):
    <root>/15 Young Healthy Control/<Name S>/*.wav          + "15 YHC.xlsx"   (name, surname, sex, age)
    <root>/22 Elderly Healthy Control/<NAME S>/*.wav
    <root>/28 People with Parkinson's disease/<1-5|6-10|11-16|17-28>/<Name S>/*.wav
File names: <item><code><yy><sex><date>.wav, e.g. B1cdaopmoe67M2605161902.wav
    item  B1/B2 reading of "Il ramarro della zia", FB1 phonetically balanced phrases, PR1 word list,
          D1/D2 /pa/ and /ta/ repetition, VA1..VU2 two phonations of each sustained vowel
    code  shuffled letters of the speaker's name, yy = birth year, sex = M/F

Tasks written (column "task"):  reading (B1, B2), phrases (FB1), words (PR1), ddk (D1, D2),
vowel (VA..VU). Young controls only recorded reading and words.

Corpus quirks handled here:
  * The same patient appears in two PD folders (Roberto R in 1-5 and 11-16, Nicola S and Vito S in
    6-10 and 11-16; recorded in 2016 and again in 2017). They are merged into one speaker using the file
    code (letters, birth year, sex), so speaker-split folds never put one person on both sides. The
    Vito S in 17-28 has another code and birth year and stays a separate speaker.
  * Young-control file codes are copy-pasted (all "...94M..."), so their sex and age come from
    15 YHC.xlsx instead. For elderly controls and patients sex comes from the code and age is
    approximately recording year - birth year (several folder names do not match their table rows).
  * Byte-identical files of one speaker (Giulia P: B2 == B1) are kept once.
  * 10 patients were recorded at 44.1 kHz, every other file at 16 kHz (column orig_sr): the recording
    setup differs by group, so check it in the trivial-feature baseline.

label: 1 = Parkinson's disease, 0 = healthy control. Column "group": pd / ehc / yhc.
Young controls are left out by default, because PD vs young controls is largely an age contrast;
--with_young adds them (they also add speakers for the ASV trials).

Usage:
    python health/data/manifests/make_manifest_ipvs.py <root> health/data/manifests/ipvs.csv [--with_young]
"""
import argparse
import collections
import csv
import hashlib
import re
import sys
import unicodedata
import wave
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

GROUPS = (("young", "yhc", 0), ("elderly", "ehc", 0), ("parkinson", "pd", 1))
# some codes contain a space or underscore ("VDIET AS47M", "ubguot_t40M"); they are dropped in the key
ITEM = re.compile(r"^(VA|VE|VI|VO|VU|FB|PR|B|D)(\d)\d*([A-Za-z][A-Za-z _]*?)(\d{2})([MFmf])(\d{10,12})")
TASK = {"B": "reading", "FB": "phrases", "PR": "words", "D": "ddk",
        "VA": "vowel", "VE": "vowel", "VI": "vowel", "VO": "vowel", "VU": "vowel"}
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def read_xlsx(path: Path):
    """First worksheet as a list of rows (list of str), standard library only."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]
        rows = []
        for r in ET.fromstring(z.read(sheet)).iter(f"{{{NS['m']}}}row"):
            vals = {}
            for c in r.findall("m:c", NS):
                col = re.match(r"[A-Z]+", c.get("r")).group(0)
                idx = 0
                for ch in col:
                    idx = idx * 26 + ord(ch) - 64
                v = c.find("m:v", NS)
                txt = "" if v is None else v.text or ""
                if c.get("t") == "s" and txt:
                    txt = shared[int(txt)]
                elif c.get("t") == "inlineStr":
                    txt = "".join(t.text or "" for t in c.iter(f"{{{NS['m']}}}t"))
                vals[idx - 1] = txt
            rows.append([vals.get(i, "") for i in range(max(vals) + 1)] if vals else [])
        return rows


def young_table(group_dir: Path):
    """{normalized 'name surname': (sex m/f, age)} from 15 YHC.xlsx."""
    out = {}
    for x in group_dir.glob("*.xlsx"):
        if "code" in x.name.lower():
            continue
        for r in read_xlsx(x):
            if len(r) >= 4 and r[2].strip().upper() in ("M", "F"):
                out[norm(r[0]) + norm(r[1])] = (r[2].strip().lower(), str(int(float(r[3]))) if r[3] else "")
    return out


def approx_age(yy: str, date: str) -> str:
    rec_year = int(date[4:8]) if len(date) == 12 else 2000 + int(date[4:6])
    return str(rec_year - (1900 + int(yy)))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--with_young", action="store_true", help="also include the 15 young healthy controls")
    args = ap.parse_args()

    group_dirs = {}
    for d in sorted(p for p in args.root.iterdir() if p.is_dir()):
        for key, grp, label in GROUPS:
            if key in d.name.lower():
                group_dirs[grp] = (d, label)
    missing = {g for _, g, _ in GROUPS} - set(group_dirs)
    if missing:
        sys.exit(f"{args.root}: group folders not found for {sorted(missing)} "
                 "(expected '15 Young Healthy Control', '22 Elderly Healthy Control', "
                 "\"28 People with Parkinson's disease\")")

    rows, skipped, dup = [], [], 0
    for grp in ("yhc", "ehc", "pd"):
        if grp == "yhc" and not args.with_young:
            continue
        gdir, label = group_dirs[grp]
        spk_dirs = sorted({w.parent for w in gdir.rglob("*") if w.suffix.lower() == ".wav"})
        table = young_table(gdir) if grp == "yhc" else {}
        code2spk, used = {}, collections.Counter()
        for sd in spk_dirs:
            wavs = sorted(w for w in sd.iterdir() if w.suffix.lower() == ".wav")
            parsed = [(w, ITEM.match(w.name)) for w in wavs]
            for w, m in parsed:
                if not m:
                    skipped.append(w)
            parsed = [(w, m) for w, m in parsed if m]
            if not parsed:
                continue
            # the speaker's code = most frequent (sorted letters, birth year, sex) among its files
            codes = collections.Counter(("".join(sorted(norm(m.group(3)))), m.group(4), m.group(5).lower())
                                        for _, m in parsed)
            code = codes.most_common(1)[0][0]
            if grp == "yhc":
                sex_age = table.get(norm(sd.name))
                if sex_age is None:
                    sys.exit(f"{sd}: no row for '{sd.name}' in the young-control table")
                sex, age = sex_age
                spk = f"{grp}_{norm(sd.name)}"
            else:
                sex = code[2]
                if code in code2spk:  # same person recorded in another folder
                    spk = code2spk[code]
                    print(f"[merge] {sd.relative_to(args.root)} -> speaker {spk} (same file code)")
                else:
                    base = f"{grp}_{norm(sd.name)}"
                    used[base] += 1
                    spk = base if used[base] == 1 else f"{base}{used[base]}"
                    code2spk[code] = spk
                # from the folder's majority code: single files can carry a typo (Antonia G: one "63F")
                date = next(m.group(6) for _, m in parsed if m.group(4) == code[1])
                age = approx_age(code[1], date)
            seen_hash = set()
            for w, m in parsed:
                h = md5(w)
                if h in seen_hash:
                    dup += 1
                    print(f"[dup]   {w.relative_to(args.root)} is identical to another file of {spk}: skipped")
                    continue
                seen_hash.add(h)
                with wave.open(str(w)) as wf:
                    sr = wf.getframerate()
                rows.append({"path": str(w.resolve()), "speaker": spk, "label": str(label), "gender": sex,
                             "lang": "it", "task": TASK[m.group(1)], "prompt": "", "group": grp,
                             "item": m.group(1) + m.group(2),
                             "age": age,
                             "orig_sr": str(sr), "folder": str(sd.relative_to(args.root)).replace("\\", "/")})

    if not rows:
        sys.exit(f"no recordings found under {args.root}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["path", "speaker", "label", "gender", "lang", "task", "prompt", "group", "item", "age",
            "orig_sr", "folder"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    for f in skipped:
        print(f"[skip]  unrecognised file name: {f.relative_to(args.root)}", file=sys.stderr)
    spk = {(r["speaker"], r["group"]) for r in rows}
    by_grp = collections.Counter(g for _, g in spk)
    print(f"{args.out}: {len(rows)} files, {len(spk)} speakers ({dict(by_grp)}), "
          f"{dup} duplicate files dropped, {len(skipped)} unrecognised")
    for task in ("reading", "phrases", "words", "ddk", "vowel"):
        t = [r for r in rows if r["task"] == task]
        s = {r["speaker"] for r in t}
        print(f"  {task:8s} {len(t):4d} files, {len(s):3d} speakers "
              f"({len({r['speaker'] for r in t if r['label'] == '1'})} PD)")


if __name__ == "__main__":
    main()
