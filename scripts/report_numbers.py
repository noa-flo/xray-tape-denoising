"""Recomputes every number of the report from the stored results of the repository and compares it to the value the report prints.

    python scripts/report_numbers.py            # from the root of the repository; no GPU, no download

Prints the number of lines that agree (to the rounding of the report) and the ones that differ, and writes every line
(where it is in the report, the value printed, the value recomputed, its source) to results/report_numbers.csv.
Also recomputes the grades of the example clip live from its audio files with xdenoise.metrics and compares them to the
stored per-clip grades. Numbers taken from the literature (Mel-RoFormer 11.60 dB SDR, 16.54 M parameters of Apollo,
565 M of A2SB) and the listening tests are not recomputed.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdenoise import SR, evaluate, metrics  # noqa: E402

pd.options.display.float_format = "{:.2f}".format
pd.options.display.width = 200
display = lambda x: print(x.to_string() if hasattr(x, "to_string") else x)  # noqa: E731

R = ROOT / "results"
s1 = pd.read_csv(R / "stage1/results.csv")     # per clip, step 1 (500 test clips)
s2 = pd.read_csv(R / "stage2/results.csv")     # per clip, step 2 (same clips)
ex = json.load(open(R / "examples/examples.json"))


def load(i, k):
    y, sr = sf.read(R / f"examples/{i}__{k}.wav", always_2d=True)
    assert sr == SR
    return y.mean(1)


final = "ft1 → Apollo (h*x)"
noisy_sisdr = s1[s1.method == "noisy"].si_sdr.median()
p = R / "stage1/noisy_lsd.csv"
nl = pd.read_csv(p); noisy_lsd = nl[nl.method == "noisy"].lsd.mean(); hx_lsd = nl[nl.method == "hx"].lsd.median(); noisy_lsd_med = nl[nl.method == "noisy"].lsd.median()

cols1 = ["si_sdr", "si_sdr_low", "si_sdr_b1", "si_sdr_b2", "si_sdr_b3"]
t1 = evaluate.median_table(s1, ["noisy", "hx", "aufr33", "ft1", "ft2"], {"noisy": "Noisy input x'", "hx": "Oracle h * x"}, columns={c: evaluate.COLUMNS[c] for c in cols1})
t1.columns = ["Full", "< fc", "fc–2fc", "2fc–4fc", "> 4fc"]

t2 = pd.read_csv(R / "stage2/table2.csv").set_index("method")
t2.columns = ["Full", "< fc", "fc–2fc", "2fc–4fc", "> 4fc", "treble", "treble > 2fc", "LSD full", "LSD > fc"]

v = pd.read_csv(R / "step1/vs_x.csv")
tab = v.groupby("set").agg(clips=("file", "size"), sisdr_hx_mean=("si_sdr_hx", "mean"), sisdr_hx_median=("si_sdr_hx", "median"))

print('--- the example clip, recomputed live from its audio ---')
keys = {"noisy": "noisy", "hx": "hx", "aufr33": "aufr33", "ft1": "ft1", "ft2": "ft2", "ft1 → Apollo_rel": "ft1_apollo_rel", "ft1 → Apollo_hx": "ft1_apollo_hx"}
live = []
for e in ex:
    x = load(e["id"], "clean")
    rows, _, _ = metrics.grade_clip(x, {m: load(e["id"], k) for m, k in keys.items()}, SR, e["fc"], spectra=False)
    live += [{"clip": e["id"], "dataset": e["dataset"], "file": e["file"], **r} for r in rows]
live = pd.DataFrame(live)
display(live.drop(columns=["dataset", "file"]).set_index(["clip", "method"]).rename(columns=evaluate.COLUMNS).loc[ex[0]["id"]])

stored = s1.set_index(["dataset", "file", "method"]); diffs = []
for _, r in live[live.method.isin(["noisy", "hx", "aufr33"])].iterrows():
    key = (r.dataset, r.file, r.method)
    if key in stored.index:
        diffs.append((stored.loc[key, metrics.GRADES[:7]].astype(float) - r[metrics.GRADES[:7]].astype(float)).abs())
diffs = pd.concat(diffs, axis=1)
print(f"{diffs.shape[1]} (clip, method) pairs found in the stored results; largest difference live vs stored (dB):")
print(diffs.loc[["si_sdr", "si_sdr_low", "si_sdr_b1", "treble"]].max(axis=1).rename(index=evaluate.COLUMNS).round(2).to_string())
print("above 2 fc (median difference, dB):", diffs.loc[["si_sdr_b2", "si_sdr_b3", "treble_2fc"]].median(axis=1).round(2).tolist())

# ft1 and ft2 of the example are made with 8 s chunks (section 4), the stored grades with the 4 s of the report: the difference
s2i = s2.set_index(["dataset", "file", "method"])
eff = {}
for m in ("ft1", "ft2"):
    r = live[live.method == m].iloc[0]; k = (r.dataset, r.file, m)
    eff[m] = {"SI-SDR": r.si_sdr - stored.loc[k, "si_sdr"], "fc–2fc": r.si_sdr_b1 - stored.loc[k, "si_sdr_b1"],
              "LSD": r.lsd - s2i.loc[k, "lsd"], "LSD > fc": r.lsd_fc - s2i.loc[k, "lsd_fc"]}
print("\nft1 and ft2 on 8 s chunks (live) minus 4 s chunks (stored), dB:")
display(pd.DataFrame(eff).T.round(2))


print('--- every number of the report ---')
m2 = s2.groupby("method")[["si_sdr", "lsd", "lsd_fc"]].median()
mh = pd.read_csv(R / "stage2/apollo_hxinit_results.csv").groupby("method")[["si_sdr", "lsd", "lsd_fc"]].median()
fcs = s1[s1.method == "hx"].fc   # cutoff of the beam of each test clip
REPORT_T1 = {"noisy": [-8.09, -3.35, -26.67, -43.62, -54.99], "hx": [16.49, 19.29, 1.61, 3.41, 1.44], "aufr33": [5.34, 5.84, -24.62, -43.35, -51.86],
             "ft1": [6.69, 7.30, -20.22, -48.34, -53.28], "ft2": [7.14, 7.67, -17.86, -46.86, -52.14]}
REPORT_T2 = {"ft1": [6.69, 7.30, -20.22, -48.34, -53.27, 14.32, 13.63], "ft1 → Apollo (released → ft1)": [6.82, 7.43, -22.34, -48.17, -50.52, 9.20, 9.03],
             "ft1 → Apollo (h*x)": [7.07, 7.66, -19.45, -48.90, -54.74, 13.59, 13.18], "ft2": [7.14, 7.67, -17.86, -46.84, -52.14, 13.88, 13.44],
             "ft2 → Apollo (released → ft2)": [6.94, 7.53, -20.07, -48.37, -51.63, 9.17, 9.13], "ft2 → Apollo (h*x)": [6.33, 6.98, -20.24, -48.26, -53.32, 13.03, 12.51],
             "h * x": [16.49, 19.29, 1.61, 3.41, 1.44, 8.22, 8.92], "h * x → Apollo (h*x)": [29.82, 37.79, 19.70, 13.14, 1.55, 2.12, 2.27]}
c1 = ["Full", "< fc", "fc–2fc", "2fc–4fc", "> 4fc"]; c2 = c1 + ["LSD full", "LSD > fc"]
rep = []
def add(where, what, report, value, source, tol=0.011):
    rep.append({"where": where, "quantity": what, "report": report, "recomputed": value, "source": source, "ok": (abs(report - value) <= tol) if value == value else None})

# Table I, recomputed from the per-clip grades
for m, vals in REPORT_T1.items():
    for c, v in zip(c1, vals): add("Table I", f"{m}, {c}", v, t1.loc[{"noisy": "Noisy input x'", "hx": "Oracle h * x"}.get(m, m), c], "stage1/results.csv")
# Table II against the medians of table2.csv; the rows with a per-clip file are also recomputed
perclip = {"ft1": "ft1", "ft2": "ft2", "h * x": "hx"}
for m, vals in REPORT_T2.items():
    for c, v in zip(c2, vals):
        add("Table II", f"{m}, {c}", v, t2.loc[m, c], "stage2/table2.csv")
for m, k in perclip.items():
    for c, col in [("Full", "si_sdr"), ("LSD full", "lsd"), ("LSD > fc", "lsd_fc")]:
        add("Table II", f"{m}, {c} (per clip)", REPORT_T2[m][c2.index(c)], m2.loc[k, col], "stage2/results.csv")
for m, k in [("ft1 → Apollo (h*x)", "hxz_ft1"), ("ft2 → Apollo (h*x)", "hxz_ft2"), ("ft1 → Apollo (h*x → ft1)", "hxi_ft1"), ("ft2 → Apollo (h*x → ft2)", "hxi_ft2"), ("ft2 → Apollo v2 (released → ft2)", "apo2_ft2"), ("h * x → Apollo (h*x)", "apo_hx")]:
    for c, col in [("Full", "si_sdr"), ("LSD full", "lsd"), ("LSD > fc", "lsd_fc")]:
        ref = REPORT_T2[m][c2.index(c)] if m in REPORT_T2 else t2.loc[m, c]   # variants not in Table II: compared to table2.csv
        add("Table II" if m in REPORT_T2 else "Other variants", f"{m}, {c} (per clip, h*x-init file)", ref, mh.loc[k, col], "stage2/apollo_hxinit_results.csv")
for m, k in [("ft1 → Apollo (released → ft1)", "apo_ft1"), ("ft2 → Apollo (released → ft2)", "apo_ft2")]:
    for c, col in [("Full", "si_sdr"), ("LSD full", "lsd"), ("LSD > fc", "lsd_fc")]:
        add("Table II", f"{m}, {c} (per clip)", REPORT_T2[m][c2.index(c)], m2.loc[k, col], "stage2/results.csv")
# in the text
add("Abstract / I", "noisy input SI-SDR (median)", -8.1, noisy_sisdr, "stage1/results.csv", 0.06)
add("Abstract / I", "noisy input LSD (mean)", 40.6, noisy_lsd, "stage1/noisy_lsd.csv", 0.06)
add("Abstract / I", "final SI-SDR", 7.07, t2.loc[final, "Full"], "stage2/table2.csv")
add("Abstract / I", "final LSD", 13.59, t2.loc[final, "LSD full"], "stage2/table2.csv")
add("II-C", "step 1 SI-SDR on the training tracks (mean over the clips of vs_x.csv)", 7.51, tab.loc["train", "sisdr_hx_mean"], "step1/vs_x.csv (mean)")
add("II-C", "step 1 SI-SDR on the test tracks", 7.32, tab.loc["test", "sisdr_hx_mean"], "step1/vs_x.csv (mean)")
add("II-C", "stage 1 restores up to about 5.5 kHz = 2 fc", 5500, 2 * fcs.median(), "stage1/results.csv (median fc)", 750)
add("III-A", "aufr33 SI-SDR (median)", 5.34, t1.loc["aufr33", "Full"], "stage1/results.csv")
add("III-A", "ft1 SI-SDR (median)", 6.69, t1.loc["ft1", "Full"], "stage1/results.csv")
add("III-B", "Apollo after fine-tuning, with ft1", 6.82, m2.loc["apo_ft1", "si_sdr"], "stage2/results.csv")
add("III-B", "Apollo after fine-tuning, with ft2", 6.94, m2.loc["apo_ft2", "si_sdr"], "stage2/results.csv")
add("III-B", "Apollo before fine-tuning, with ft1", 3.45, m2.loc["rel_ft1", "si_sdr"], "stage2/results.csv")
add("III-B", "Apollo before fine-tuning, with ft2", 3.90, m2.loc["rel_ft2", "si_sdr"], "stage2/results.csv")
add("III-B", "Apollo_hx with ft1", 7.07, t2.loc[final, "Full"], "stage2/table2.csv")
add("IV", "ft1 → Apollo_hx LSD full / above fc", 13.59, t2.loc[final, "LSD full"], "stage2/table2.csv")
add("IV", "ft1 → Apollo_hx LSD above fc", 13.18, t2.loc[final, "LSD > fc"], "stage2/table2.csv")
add("IV", "ft2 SI-SDR", 7.14, t2.loc["ft2", "Full"], "stage2/table2.csv")
add("IV", "ft2 LSD full", 13.88, t2.loc["ft2", "LSD full"], "stage2/table2.csv")
add("IV", "ft2 LSD above fc", 13.44, t2.loc["ft2", "LSD > fc"], "stage2/table2.csv")
add("V", "SI-SDR of the final model", 7.07, t2.loc[final, "Full"], "stage2/table2.csv")
chk = pd.DataFrame(rep)
print(f"{len(chk)} numbers: {int((chk.ok == True).sum())} ok, {int((chk.ok == False).sum())} differ, {int(chk.ok.isna().sum())} not computable here")
if (chk.ok != True).any():
    print("lines that differ or cannot be computed:")
    print(chk[chk.ok != True].round(3).to_string())
chk.to_csv(R / "report_numbers.csv", index=False)
print(f"all lines: {R / 'report_numbers.csv'}")
