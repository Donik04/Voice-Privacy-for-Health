#!/usr/bin/env python3
"""Build the manifest CSV for the Saarbruecken Voice Database (Zenodo record 16874898).

Layout after health/data/download/download_saarbruecken.sh:
    <root>/<category>/overview.csv
    <root>/<category>/<recording id>/sentences/<id>-phrase.nsp
    <root>/<category>/<recording id>/vowels/<id>-{a,i,u}_{n,l,h,lhl}.nsp, <id>-iau.nsp
overview.csv columns: AufnahmeID, AufnahmeTyp (n = healthy, p = pathological), AufnahmeDatum,
Diagnose, SprecherID, Geburtsdatum, Geschlecht (m / w), Pathologien.

Tasks written:
    phrase  "Guten Morgen, wie geht es Ihnen?"  (running speech: every system except English-only B3)
    vowel   sustained /a/ /i/ /u/ at normal pitch (no words: signal-level systems only)
Speaker = SprecherID (a speaker can have several sessions). A recording that appears in several
category zips (several diagnoses) is kept once. EGG channel files are ignored.

Usage:
    python health/data/manifests/make_manifest_saarbruecken.py <root> health/data/manifests/saarbruecken.csv
"""
import csv
import sys
from datetime import date
from pathlib import Path

PROMPT = "Guten Morgen, wie geht es Ihnen?"
VOWELS = ("a_n", "i_n", "u_n")


def age(birth: str, rec: str) -> str:
    try:
        b, r = date.fromisoformat(birth), date.fromisoformat(rec)
        return str(r.year - b.year - ((r.month, r.day) < (b.month, b.day)))
    except ValueError:
        return ""


def main(root: Path, out: Path):
    rows, seen, n_rec = [], set(), 0
    for ov in sorted(root.rglob("overview.csv")):
        cat_dir = ov.parent
        for rec in csv.DictReader(open(ov, newline="", encoding="utf-8-sig")):
            rid = rec["AufnahmeID"].strip()
            if rid in seen:
                continue
            d = cat_dir / rid
            if not d.is_dir():
                continue
            seen.add(rid); n_rec += 1
            healthy = rec["AufnahmeTyp"].strip().lower() == "n" or cat_dir.name.lower() == "healthy"
            g = {"m": "m", "w": "f", "f": "f"}.get(rec["Geschlecht"].strip().lower()[:1])
            if g is None:
                print(f"[skip] {rid}: unknown gender {rec['Geschlecht']!r}", file=sys.stderr)
                continue
            common = {"speaker": rec["SprecherID"].strip(), "label": "0" if healthy else "1", "gender": g,
                      "lang": "de", "recording": rid,
                      "diagnosis": "healthy" if healthy else (rec.get("Pathologien") or cat_dir.name).strip(),
                      "age": age(rec.get("Geburtsdatum", ""), rec.get("AufnahmeDatum", ""))}
            f = d / "sentences" / f"{rid}-phrase.nsp"
            if f.exists():
                rows.append({"path": str(f.resolve()), **common, "task": "phrase", "prompt": PROMPT})
            for v in VOWELS:
                f = d / "vowels" / f"{rid}-{v}.nsp"
                if f.exists():
                    rows.append({"path": str(f.resolve()), **common, "task": "vowel", "prompt": ""})
    if not rows:
        sys.exit(f"no recordings found under {root} (expected <category>/overview.csv)")
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["path", "speaker", "label", "gender", "lang", "task", "prompt", "recording", "diagnosis", "age"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    spk = {(r["speaker"], r["label"]) for r in rows}
    print(f"{out}: {n_rec} recordings, {len({s for s, _ in spk})} speakers "
          f"({len({s for s, l in spk if l == '1'})} pathological), "
          f"{sum(r['task'] == 'phrase' for r in rows)} phrases, {sum(r['task'] == 'vowel' for r in rows)} vowels")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
