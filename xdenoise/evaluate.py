"""Grades of the pipelines on a set of test clips, against the clean clip x (Tables I and II of the report).

    python -m xdenoise.evaluate --clips <test clips> --out results/mine \
        --denoisers aufr33 ft1 ft2 --apollo hx=weights/apollo_hx/best_model.pth released=released

`--clips` is a folder with `index.jsonl` (rows: id, dataset, file, group, fc) and the clips `noisy/<id>.wav`, `hx/<id>.wav`
(h * x, what a perfect denoiser gives) and `x/<id>.wav` (the clean clip as the simulator reads it): the part of the data
that TEP makes, see the README, "Data format". For each clip, each denoiser is run on the noisy clip, then each Apollo on its
output; every output is graded against x (metrics.py). Methods are named `noisy`, `hx`, `<denoiser>` and
`<denoiser>+<apollo>`. Written to `--out`: results.csv (one row per clip and method), spectra.npz (coherence and level per
f / fc), summary.json (medians). It can be stopped and run again: the clips done are skipped.
`median_table` gives the tables of the report from a results.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from . import SR, metrics

FIELDS = ["dataset", "file", "group", "fc", "method", *metrics.GRADES]
COLUMNS = {"si_sdr": "SI-SDR", "si_sdr_low": "< fc", "si_sdr_b1": "fc–2fc", "si_sdr_b2": "2fc–4fc", "si_sdr_b3": "> 4fc",
           "treble": "treble", "treble_2fc": "treble > 2fc", "lsd": "LSD", "lsd_fc": "LSD > fc"}


def median_table(df, methods, labels=None, columns=COLUMNS):
    """Median over the clips of each grade (rows: `methods` in this order, named by `labels`), as in the tables of the report."""
    med = df.groupby("method")[[c for c in columns if c in df]].median().reindex(methods)
    med.columns = [columns[c] for c in med.columns]
    med.index = [(labels or {}).get(m, m) for m in med.index]
    return med


def _read(path):
    y, sr = sf.read(path, dtype="float64", always_2d=True)
    assert sr == SR, f"{path}: {sr} Hz"
    return y.mean(axis=1)


def run(clips, out, denoisers=("ft1",), apollos=None, max_clips=None, device=None):
    """Runs the pipelines on the clips and writes results.csv, spectra.npz and summary.json in `out`."""
    from . import apollo, melband

    clips, out = Path(clips), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    apollos = apollos or {}
    rows = [json.loads(line) for line in (clips / "index.jsonl").read_text().splitlines() if line.strip()]
    rows = rows[:max_clips] if max_clips else rows
    methods = ["noisy", "hx", *denoisers, *[f"{d}+{a}" for d in denoisers for a in apollos]]
    results = out / "results.csv"
    done = set()
    if results.exists():
        done = {(r["dataset"], r["file"]) for r in csv.DictReader(open(results))}
    todo = [r for r in rows if (r["dataset"], r["file"]) not in done]
    print(f"{len(rows)} clips, {len(done)} already graded; methods: {', '.join(methods)}", flush=True)
    if not todo:
        return pd.read_csv(results)

    nets = {d: melband.load(d, device) for d in denoisers}
    models = {a: apollo.load(apollo.released_weights() if ckpt == "released" else ckpt, device) for a, ckpt in apollos.items()}
    new, spectra, keys = not results.exists(), {}, []
    with open(results, "a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        for i, r in enumerate(todo, 1):
            noisy, hx, x = (_read(clips / d / f"{r['id']}.wav") for d in ("noisy", "hx", "x"))
            outs = {"noisy": noisy, "hx": hx}
            for d, (net, chunk) in nets.items():
                outs[d] = melband.denoise(net, noisy, chunk, overlap=4, batch_size=4).astype(np.float64)
                for a, m in models.items():
                    outs[f"{d}+{a}"] = apollo.restore(m, outs[d])
            graded, coh, level = metrics.grade_clip(x, outs, SR, r["fc"])
            writer.writerows({"dataset": r["dataset"], "file": r["file"], "group": r["group"], "fc": round(r["fc"], 1), **g}
                             for g in graded)
            f.flush()
            keys.append(f"{r['dataset']}/{r['file']}")
            for m in methods:
                spectra.setdefault(f"coh__{m}", []).append(coh[m])
                spectra.setdefault(f"level__{m}", []).append(level[m])
            print(f"  {i}/{len(todo)}", flush=True)
    np.savez_compressed(out / "spectra.npz", freq=metrics.FREQ, keys=np.array(keys),
                        **{k: np.stack(v) for k, v in spectra.items()})
    df = pd.read_csv(results)
    summary = {m: {g: float(df[df.method == m][g].median()) for g in metrics.GRADES} for m in methods}
    (out / "summary.json").write_text(json.dumps({"clips": int(df["file"].nunique()), "median": summary}, indent=1))
    print(median_table(df, methods).round(2).to_string())
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--denoisers", nargs="+", default=["ft1"], help="aufr33, ft1, ft2 or a path to weights")
    p.add_argument("--apollo", nargs="*", default=[], metavar="NAME=CKPT", help="e.g. hx=weights/apollo_hx/best_model.pth released=released")
    p.add_argument("--max-clips", type=int, default=None)
    args = p.parse_args()
    run(args.clips, args.out, args.denoisers, dict(a.split("=", 1) for a in args.apollo), args.max_clips)
