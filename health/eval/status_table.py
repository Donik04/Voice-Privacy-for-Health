#!/usr/bin/env python3
"""One table: for every (dataset, system) show each evaluator's headline result, or PENDING if that
evaluator hasn't written a result for it yet, or n/a if it doesn't apply.

    python health/eval/status_table.py                 # print to stdout
    python health/eval/status_table.py --csv status.csv   # also write status.csv (+ status.md)

Columns (headline metric per evaluator; summary.csv/summarize.py has every metric, this is just the
fast overview of what's finished):
    checks        check_outputs.py status (OK / WARN / FAIL)
    wer           eval_wer.py WER%, ref_type=prompt, group=all (n/a for sustained-vowel / DDK datasets,
                  which eval_wer.py skips by design)
    diag_auc      eval_diagnosis.py speaker-level AUC, feature=wavlm (condition: orig for the orig row,
                  else the first of matched/pooled/mismatched that exists)
    marker_ccc    eval_markers.py median utterance-level CCC over the core Praat markers
    eer_oo/oa/aa  eval_asv.py EER%, group=all (oo only on the orig row; oa/aa on anonymized systems)
PENDING = that (dataset, system) has no row yet in the evaluator's result file.
"""
import argparse
import re

import pandas as pd

from common import DATA, EXP, ORIG, REPO, write_csv

# anon_suffix values of every system (same regex as status.sh's ANON_RE)
ANON_RE = re.compile(r"_(mcadams(_a[0-9]+)?|sttts|BM[1-3]|B4|asrbn_.+|knnvc|resynth)$")
PRAAT_KEY = ["f0_mean_hz", "f0_sd_st", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "cpps_db",
             "f1_hz", "f2_hz", "speech_rate", "articulation_rate", "pause_ratio"]
PENDING = "PENDING"


def read_all(sub, name):
    """Every exp/health_eval/<sub>/*/<name>, concatenated, tagged with its directory name as _dir."""
    fs = [f for f in sorted((EXP / sub).glob(f"*/{name}")) if not f.parent.name.startswith("_")]
    if not fs:
        return None
    return pd.concat([pd.read_csv(f).assign(_dir=f.parent.name) for f in fs], ignore_index=True)


def datasets_and_systems():
    """{dataset: [systems]} from data/<dataset>/labels.csv and data/<dataset>_<system>/wav.scp,
    the same discovery status.sh uses."""
    datasets = sorted(p.parent.name for p in DATA.glob("*/labels.csv")
                       if not p.parent.name.startswith("warmup") and not ANON_RE.search(p.parent.name))
    out = {}
    for ds in datasets:
        syss = sorted(d.name[len(ds) + 1:] for d in DATA.glob(f"{ds}_*")
                      if (d / "wav.scp").is_file()
                      and not any(d.name.startswith(o + "_") for o in datasets
                                  if o != ds and o.startswith(ds + "_")))
        out[ds] = syss
    return out


def fmt(v, nd=3):
    if v is None or pd.isna(v):
        return "nan"
    return round(float(v), nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="also write the table here (and a .md next to it)")
    args = ap.parse_args()

    ds_syss = datasets_and_systems()
    checks = read_all("checks", "summary.csv")      # no native 'dataset' column: use _dir
    markers = read_all("markers", "agreement.csv")
    wer = read_all("wer", "summary.csv")
    diag = read_all("diagnosis", "summary.csv")
    asv = read_all("asv", "results.csv")             # 'dataset' here is always the test dataset,
                                                      # even for cross-task enrollment (saarb_phrase
                                                      # enrolled from saarb_vowel still rows dataset=saarb_phrase)

    rows = []
    for ds, syss in ds_syss.items():
        no_wer = ds.endswith(("_vowel", "_ddk"))
        for sys_ in [ORIG] + syss:
            row = {"dataset": ds, "system": sys_}

            c = checks[(checks._dir == ds) & (checks.system == sys_)] if checks is not None else None
            row["checks"] = c.status.iloc[0] if c is not None and len(c) else PENDING

            if no_wer:
                row["wer"] = "n/a"
            else:
                w = (wer[(wer.dataset == ds) & (wer.system == sys_) & (wer.ref_type == "prompt")
                         & (wer.group == "all")] if wer is not None else None)
                row["wer"] = fmt(w.wer.iloc[0], 1) if w is not None and len(w) else PENDING

            dd = diag[(diag.dataset == ds) & (diag.system == sys_) & (diag.feature == "wavlm")] \
                if diag is not None else None
            pick = None
            if dd is not None and len(dd):
                for cond in (["orig"] if sys_ == ORIG else ["matched", "pooled", "mismatched"]):
                    m = dd[dd.condition == cond]
                    if len(m):
                        pick = m.auc_spk_mean.iloc[0]
                        break
                if pick is None:
                    pick = dd.auc_spk_mean.iloc[0]
            row["diag_auc"] = fmt(pick) if dd is not None and len(dd) else PENDING

            mm = markers[(markers.dataset == ds) & (markers.system == sys_)
                         & (markers.marker.isin(PRAAT_KEY))] if markers is not None else None
            row["marker_ccc"] = fmt(mm.ccc_utt.median()) if mm is not None and len(mm) else PENDING

            aa = asv[(asv.dataset == ds) & (asv.system == sys_) & (asv.group == "all")] \
                if asv is not None else None
            if sys_ == ORIG:
                oo = aa[aa.scenario == "OO"] if aa is not None else None
                row["eer_oo"] = fmt(oo.EER.iloc[0], 1) if oo is not None and len(oo) else PENDING
                row["eer_oa"] = row["eer_aa"] = "n/a"
            else:
                row["eer_oo"] = "n/a"
                for scen, col in (("OA", "eer_oa"), ("AA", "eer_aa")):
                    s = aa[aa.scenario == scen] if aa is not None else None
                    row[col] = fmt(s.EER.iloc[0], 1) if s is not None and len(s) else PENDING

            rows.append(row)

    out = pd.DataFrame(rows)
    out["_o"] = out.system != ORIG
    out = out.sort_values(["dataset", "_o", "system"]).drop(columns="_o")

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", None):
        print(out.to_string(index=False))
    n_pending = (out.drop(columns=["dataset", "system"]) == PENDING).sum().sum()
    print(f"\n{n_pending} evaluator x (dataset, system) cells still PENDING")

    if args.csv:
        csv_path = REPO / args.csv
        md_path = csv_path.with_suffix(".md")
        write_csv(out, csv_path)
        try:
            md = out.to_markdown(index=False)
        except ImportError:
            md = out.to_string(index=False)
        md_path.write_text(md + "\n", encoding="utf-8")
        print(f"wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
