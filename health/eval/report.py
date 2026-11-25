#!/usr/bin/env python3
"""One self-contained HTML page with every evaluation result, per dataset.

Reads exp/health_eval/ (summary.csv and every evaluator's result CSVs) and writes
exp/health_eval/report.html: no server, no internet, open it in any browser. Click a column header to sort.

    python health/eval/report.py                     # after summarize.py (or any eval run)
    python health/eval/report.py --out my.html
Copy it to your laptop:  scp <user>@<cluster>:<repo>/exp/health_eval/report.html .
"""
import argparse
import html
from datetime import datetime
from pathlib import Path

import pandas as pd

from common import EXP

ALIASES = {"asrbn_hifigan_bn_tdnnf_wav2vec2_vq_48_v1": "B5", "sttts": "B3"}

# (evaluator dir, file, title, what the columns mean)
SECTIONS = [
    ("checks", "summary.csv", "5 · Output checks",
     "Sanity of each anonymized copy: missing / silent / clipped / unreadable files, duration ratio. "
     "status OK / WARN / FAIL; notes says why."),
    ("checks", "problems.csv", "5 · Flagged utterances", "The individual utterances behind a WARN / FAIL."),
    ("asv", "results.csv", "1 · Speaker verification (privacy)",
     "EER % of an ECAPA attacker. OO = original vs original (baseline), OA = anonymized trials vs original "
     "enrollment (ignorant attacker), AA = both anonymized (lazy-informed), SI = both anonymized, semi-informed "
     "(back-end adapted on anonymized speech of other speakers; scored only on speaker-disjoint within-fold "
     "trials, so its n_target / n_nontarget are smaller; the orig row's SI is the same back-end on original "
     "speech). EER_cos_same_trials = plain cosine on the SI trials (SI minus it = what the adaptation adds). "
     "EER_ci_lo/hi = 95 % speaker-bootstrap CI. trials_dropped = trials of the design with a missing "
     "embedding. Higher = more private; 50 = chance."),
    ("diagnosis", "summary.csv", "2 · Diagnosis classifier (health utility / leakage)",
     "Speaker-level AUC of a patient-vs-control classifier. auc_spk_mean close to the orig row = health "
     "information kept. delta_auc_spk = AUC_anon - AUC_orig (matched). hlr = (AUC_anon-.5)/(AUC_orig-.5): "
     "1 = all health information kept, 0 = none. Conditions: mismatched (train orig, test anon), matched "
     "(train+test anon), pooled / pooled_loo (attacker trained on all systems)."),
    ("diagnosis", "contrasts.csv", "2 · Leakage beyond recording conditions",
     "delta = AUC(feature_a) - AUC(feature_b) on the same speakers, paired speaker-bootstrap CI. feature_b = "
     "trivial_channel (level, noise floor, clipping, sample rate, non-speech spectrum) or trivial: does a voice "
     "attacker beat the recording-condition floor? X+trivial_channel vs X: what channel adds on top."),
    ("markers", "agreement.csv", "3 · Clinical acoustic markers",
     "Per Praat/openSMILE marker: ccc_utt = utterance-level agreement with the original (1 = identical); "
     "g_orig / g_anon = patient-vs-control effect size before / after; retention = g_anon / g_orig (1 = kept), "
     "interpreted only where effect_ok (|g_orig| >= 0.5, CI excludes 0); delta_g = g_anon - g_orig. *_ci_lo/hi: "
     "95 % speaker-bootstrap CIs. retention_class: retained / attenuated / amplified / lost / reversed / "
     "no_baseline_effect."),
    ("markers", "sweep.csv", "3 · McAdams alpha sweep",
     "Retention per alpha for markers with a baseline effect; slope CI excluding 0 = a real trend; "
     "n_steps_down_sig = drops between neighbouring alphas whose CI excludes 0 (non-monotonic beyond noise)."),
    ("vowel", "summary.csv", "6 · Sustained-vowel identity (content utility without words)",
     "Accuracy of a vowel classifier (/a/ /i/ /u/ ...). formants = raw F1-F3, formants_norm = z-scored within "
     "the session, wavlm = WavLM. mismatched = trained on original speech, matched = trained on anonymized. "
     "delta_acc = change vs original, paired CI."),
    ("wer", "summary.csv", "4 · Intelligibility (WER)",
     "Whisper WER %. ref_type prompt = against the prompt text, asr_orig = against Whisper's transcript of "
     "the original. Lower = more intelligible. group all / label0 (control) / label1 (patient). wer_ci = "
     "speaker-bootstrap CI; delta_wer = WER - WER(orig) on the same utterances; word_acc = single-word items "
     "recognised exactly."),
]

SUMMARY_HELP = {
    "check_status": "output checks: OK / WARN / FAIL",
    "eer_OO": "EER % original vs original (orig row only)",
    "eer_OA": "EER % anonymized vs original enrollment ↑ more private",
    "eer_AA": "EER % anonymized vs anonymized enrollment ↑ more private",
    "eer_SI": "EER % semi-informed attacker (back-end adapted to the anonymizer, within-fold trials; orig row: "
              "same back-end on original speech) ↑ more private",
    "marker_ccc_median": "median agreement of clinical markers with the original ↑ (1 = identical)",
    "eer_OO_concat": "EER % original vs original, enrollment audio concatenated",
    "eer_OA_concat": "EER % OA with concatenated enrollment ↑ more private",
    "eer_AA_concat": "EER % AA with concatenated enrollment ↑ more private",
    "marker_n_effect": "markers with a patient-vs-control effect on the original audio",
    "marker_retention_median": "median patient-vs-control effect kept, over those markers ↑ (1 = kept)",
    "marker_frac_kept": "share of those markers whose effect survives ↑",
    "marker_frac_lost": "share of those markers whose effect is lost or reversed ↓",
    "delta_wer_prompt": "WER increase vs the original audio ↓",
    "word_acc": "% single words recognised exactly ↑",
    "wer_prompt": "WER % vs prompt ↓",
    "wer_asr_orig": "WER % vs Whisper on the original ↓",
}

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6a66;--line:#e3e2de;--head:#f1f0ec;--accent:#2f5d8a;--ok:#2e7d4f;--warn:#a86a00;--fail:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--muted:#9c9a94;--line:#33322f;--head:#21201e;--accent:#8ab4e0;--ok:#6cc08f;--warn:#e0a84a;--fail:#f08a80}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;padding:16px}
main{max-width:1400px;margin:auto}h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 6px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:15px;margin:20px 0 4px}p.help{color:var(--muted);margin:2px 0 8px;max-width:900px}
nav{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);z-index:2}
nav a{color:var(--accent);margin-right:14px;text-decoration:none;font-weight:600}
.wrap{overflow-x:auto;max-height:70vh;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);text-align:right}
th{background:var(--head);position:sticky;top:0;cursor:pointer;text-align:center}th:hover{color:var(--accent)}
td:first-child,th:first-child{text-align:left}tr.orig td{font-weight:600}
.OK{color:var(--ok)}.WARN{color:var(--warn)}.FAIL{color:var(--fail)}
input{font:inherit;padding:4px 8px;margin:4px 0;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg)}
details{margin:6px 0}summary{cursor:pointer;color:var(--muted)}
"""

JS = """
document.querySelectorAll('th').forEach(th=>th.addEventListener('click',()=>{
 const t=th.closest('table'),i=[...th.parentNode.children].indexOf(th),b=t.tBodies[0],asc=th.dataset.asc!=='1';
 t.querySelectorAll('th').forEach(h=>delete h.dataset.asc);th.dataset.asc=asc?'1':'0';
 const v=r=>{const s=r.children[i].textContent.trim(),n=parseFloat(s);return isNaN(n)?s:n};
 [...b.rows].sort((x,y)=>{const a=v(x),c=v(y);return (a>c?1:a<c?-1:0)*(asc?1:-1)}).forEach(r=>b.appendChild(r));}));
document.querySelectorAll('input[data-f]').forEach(inp=>inp.addEventListener('input',()=>{
 const q=inp.value.toLowerCase(),t=document.getElementById(inp.dataset.f);
 [...t.tBodies[0].rows].forEach(r=>r.style.display=r.textContent.toLowerCase().includes(q)?'':'none');}));
"""


def table(df, tid):
    df = df.copy()
    if "system" in df:
        df["system"] = df.system.replace(ALIASES)
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].round(3)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cls = ' class="orig"' if r.get("system") == "orig" else ""
        cells = []
        for v in r:
            s = "" if pd.isna(v) else str(v)
            k = f' class="{s}"' if s in ("OK", "WARN", "FAIL") else ""
            cells.append(f"<td{k}>{html.escape(s)}</td>")
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")
    return (f'<input data-f="{tid}" placeholder="filter rows…"><div class="wrap"><table id="{tid}">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "report.html"))
    args = ap.parse_args()

    summ = pd.read_csv(EXP / "summary.csv") if (EXP / "summary.csv").exists() else None
    dirs = {}
    for ev, fname, *_ in SECTIONS:
        for f in sorted((EXP / ev).glob(f"*/{fname}")):
            if not f.parent.name.startswith("_"):
                dirs.setdefault(f.parent.name.split("__")[0], set()).add(ev)
    datasets = sorted(set(dirs) | (set(summ.dataset) if summ is not None else set()))
    if not datasets:
        raise SystemExit(f"no results under {EXP} yet")

    body, n = [], 0
    for ds in datasets:
        body.append(f'<h2 id="{ds}">{ds}</h2>')
        if summ is not None and (summ.dataset == ds).any():
            s = summ[summ.dataset == ds].drop(columns="dataset").dropna(axis=1, how="all")
            body.append("<h3>Overview (privacy vs utility)</h3>")
            helps = [f"<b>{c}</b>: {SUMMARY_HELP[c]}" for c in s.columns if c in SUMMARY_HELP]
            helps.append("<b>auc_&lt;feat&gt;_&lt;cond&gt;</b>: diagnosis AUC (compare with orig) · "
                         "<b>dauc_*</b>: AUC change vs original (≈0 = kept) · <b>hlr_*</b>: health-leakage ratio (1 = kept) · "
                         "<b>gain_*_over_channel</b>: AUC above the recording-condition attacker (≈0 = no health "
                         "signal beyond channel) · <b>vowel_acc_*</b>: vowel identity accuracy")
            body.append(f'<details><summary>column guide</summary><p class="help">{"<br>".join(helps)}</p></details>')
            n += 1
            body.append(table(s, f"t{n}"))
        for ev, fname, title, help_ in SECTIONS:
            fs = sorted((EXP / ev).glob(f"{ds}/{fname}")) + sorted((EXP / ev).glob(f"{ds}__*/{fname}"))
            for f in fs:
                df = pd.read_csv(f)
                if df.empty:
                    continue
                df = df.drop(columns=[c for c in ("dataset",) if c in df])
                extra = f" ({f.parent.name})" if f.parent.name != ds else ""
                body.append(f"<h3>{title}{html.escape(extra)}</h3><p class='help'>{help_}<br>"
                            f"<code>{html.escape(str(f.relative_to(EXP.parent.parent)))}</code></p>")
                n += 1
                body.append(table(df, f"t{n}"))

    nav = "".join(f'<a href="#{d}">{d}</a>' for d in datasets)
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>Health Eval Results</title>"
            f"<style>{CSS}</style></head><body><main><h1>Health-preserving anonymization: evaluation results</h1>"
            f"<p class='help'>Generated {datetime.now():%Y-%m-%d %H:%M} from {html.escape(str(EXP))}. "
            f"Click a header to sort; type in a filter box to narrow rows (e.g. a system name).</p>"
            f"<nav>{nav}</nav>{''.join(body)}</main><script>{JS}</script></body></html>")
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out}  ({len(datasets)} datasets, {n} tables)")


if __name__ == "__main__":
    main()
