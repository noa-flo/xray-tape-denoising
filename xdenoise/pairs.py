"""Fine-tuning of Mel-Band RoFormer (aufr33 Denoise) with ZFTurbo's train.py: training pairs and training config.

    python -m xdenoise.pairs pairs  --source <clips> --out <pairs>            [--target hx|x]
    python -m xdenoise.pairs config --out <run>/config.yaml --batch 8
    python -m xdenoise.pairs keep   --results <run> --dest <checkpoints>/<run> --last

The (clean, noisy) clips are made by TEP, the tape and X-ray emulation of the PSI (not in this repository). `pairs` starts
after it, from a folder `--source` with `index.jsonl` (one JSON row per noisy clip, paths relative to the folder):
    dataset, file_name, group, noisy, hx, x, fc, silent (optional), x_gain (optional, default 1)
- noisy: the noisy clip x' = h * x + n; hx: h * x, the clean clip read by the same beam without noise; x: the clean clip
  as the simulator reads it (aligned with hx, sample by sample); fc: cutoff of the beam (Hz, beam.py);
- hx is computed (not stored with the clips): the clean clip through TEP's beam stage alone (noises off, the beam settings of the clip),
  when the pairs are made on the cluster; x is the clean clip read at positions k (n - 1) / n (as the simulator reads it).
- x_gain: the factor a such that a * (x through the beam) = h * x, i.e. the level of x that gives hx back (1 if unknown);
- group: clips that must stay in the same split (the segments of one track), so the model is never tested on a sound it
  was trained on.
Output: one folder per pair, in the layout of ZFTurbo's dataset type 4:
    train/<pair>/dry.wav, other.wav          target, noise   (mixture = dry + other, made by the loader)
    valid/<pair>/mixture.wav, dry.wav, other.wav
- target `hx` (ft1): dry = the clean clip read by the beam, at the level it has in the noisy clip. hx has its own level,
  the noisy clip has (signal + noise) at 0.98: dry is hx scaled by its least-squares projection on the noisy clip (the noise
  is not correlated with it), so that noisy = dry + other with `other` the noise only.
- target `x` (ft2): dry = x at the same level (x_gain * projection), the model has to undo the beam too.
- split by `group`: VALID_FRACTION of the groups of each dataset are not trained on; at most VALID_MAX of their pairs are
  written to valid/ (validation runs at every epoch), the others are held out as the test set. Saved in split.json.
- float32 WAV, 44.1 kHz: mono in train/ (the loader copies it to both channels), stereo in valid/.
"""
import argparse
import json
import os
import random
import re
import sys
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import SR

MUSIC = ["MedleyDB", "MusicNet", "RWC", "UNAGI", "musdb"]  # not DAPS (speech), not ESC-50 (environmental sounds)


def read_index(source, datasets=None, keep_silent=False):
    """[row of index.jsonl] of the clips of `datasets` (all if None)."""
    rows = [json.loads(line) for line in (Path(source) / "index.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if (datasets is None or r["dataset"] in datasets) and (keep_silent or not r.get("silent"))]
    for r in rows:
        print(f"{r['dataset']:10s} {r['file_name']}", flush=True) if len(rows) < 5 else None
    return rows


def split_groups(rows, valid_fraction, valid_max, seed):
    """({(dataset, group): "train" | "valid"}, chosen): VALID_FRACTION of the groups of each dataset are not trained on;
    `chosen` are the indices of the VALID_MAX pairs of them, drawn evenly over the datasets, used for validation."""
    rng = random.Random(seed)
    split, valid_pairs = {}, {}
    for name in sorted({r["dataset"] for r in rows}):
        groups = sorted({r["group"] for r in rows if r["dataset"] == name})
        rng.shuffle(groups)
        n_valid = max(1, round(len(groups) * valid_fraction))
        for i, g in enumerate(groups):
            split[(name, g)] = "valid" if i < n_valid else "train"
        valid_pairs[name] = [k for k, r in enumerate(rows) if r["dataset"] == name and split[(name, r["group"])] == "valid"]
    chosen, per = set(), {n: rng.sample(v, len(v)) for n, v in valid_pairs.items()}
    while len(chosen) < valid_max and any(per.values()):
        for n in sorted(per):
            if per[n] and len(chosen) < valid_max:
                chosen.add(per[n].pop())
    return split, chosen


def pair_name(row):
    return re.sub(r"[^\w.-]+", "_", f"{row['dataset']}__{Path(row['file_name']).stem}")


def to_rate(x, sr):
    if sr == SR:
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    g = gcd(int(sr), SR)
    return resample_poly(x, SR // g, int(sr) // g).astype(np.float32)


def make_pair(job):
    """Writes one pair; returns its meta (dict) or {"error": ...}."""
    import soundfile as sf

    source, out, row, split, target = job
    try:
        read = lambda key: (lambda y: y.mean(1) if y.ndim > 1 else y)(sf.read(Path(source) / row[key], dtype="float64")[0])  # noqa: E731
        noisy, sr = sf.read(Path(source) / row["noisy"], dtype="float64")
        noisy = noisy.mean(1) if noisy.ndim > 1 else noisy
        hx = np.zeros_like(noisy) if row.get("silent") else read("hx")
        n = min(len(noisy), len(hx))
        noisy, hx = noisy[:n], hx[:n]
        energy = float(np.dot(hx, hx))
        k = float(np.dot(noisy, hx)) / energy if energy > 0 else 0.0
        if energy > 0 and k <= 0:
            return {"error": f"{row['dataset']}/{row['file_name']}: projection {k:.3g} <= 0"}
        dry = k * hx  # the sound at its level in the noisy clip
        if target == "x":
            x = read("x")
            dry = k * row.get("x_gain", 1.0) * np.pad(x, (0, max(0, n - len(x))))[:n] if energy > 0 else np.zeros_like(noisy)
        mix, dry = to_rate(noisy, sr), to_rate(dry, sr)
        other = mix - dry  # the noise (and, with target x, what the beam took)
        g = 0.9 / max(np.abs(mix).max(), np.abs(dry).max(), 1e-8)  # same gain for all: mixture = dry + other
        folder = Path(out) / split / pair_name(row)
        folder.mkdir(parents=True, exist_ok=True)
        channels = (lambda y: np.stack([y, y], axis=1)) if split == "valid" else (lambda y: y)
        sf.write(folder / "dry.wav", channels(dry * g), SR, subtype="FLOAT")
        sf.write(folder / "other.wav", channels(other * g), SR, subtype="FLOAT")
        if split == "valid":
            sf.write(folder / "mixture.wav", channels(mix * g), SR, subtype="FLOAT")
        snr = float(10 * np.log10(np.sum(dry ** 2) / max(np.sum(other ** 2), 1e-20))) if energy > 0 else None
        meta = {"name": f"{row['dataset']}/{row['file_name']}", "dataset": row["dataset"], "group": row["group"],
                "split": split, "sr": int(sr), "fc": float(row["fc"]), "seconds": len(mix) / SR, "level": k, "snr_db": snr,
                "silent": bool(row.get("silent")), "folder": f"{split}/{folder.name}", "target": target}
        (folder / "meta.json").write_text(json.dumps(meta, indent=1))  # written last: marks the pair as done
        return meta
    except Exception as e:  # noqa: BLE001
        return {"error": f"{row['dataset']}/{row.get('file_name')}: {e!r}"}


def prepare_pairs(source, out, datasets=MUSIC, valid_fraction=0.1, valid_max=300, seed=0, jobs=None, keep_silent=False,
                  limit=None, target="hx"):
    out = Path(out)
    rows = read_index(source, datasets, keep_silent)
    if not rows:
        sys.exit(f"No clip of {datasets} in {Path(source).resolve() / 'index.jsonl'}")
    split, chosen = split_groups(rows, valid_fraction, valid_max, seed)
    params = {"source": str(Path(source).resolve()), "datasets": sorted({r["dataset"] for r in rows}), "valid_fraction": valid_fraction,
              "valid_max": valid_max, "seed": seed, "keep_silent": keep_silent, "sr": SR, "n_clips": len(rows), "target": target}
    if (out / "params.json").exists() and json.loads((out / "params.json").read_text()) != params:
        sys.exit(f"{out} was made with other settings or data: use another --out, or delete it yourself.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params, indent=1))
    (out / "split.json").write_text(json.dumps(
        {s: sorted(f"{n}/{g}" for (n, g), v in split.items() if v == s) for s in ("train", "valid")}, indent=1))

    todo, done = [], []
    for k, row in enumerate(rows):
        s = split[(row["dataset"], row["group"])]
        s = "train" if s == "train" else ("valid" if k in chosen else None)
        if s is None:
            continue  # held out: not trained on, not in the validation (the test set)
        (done if (out / s / pair_name(row) / "meta.json").exists() else todo).append((str(source), out, row, s, target))
    todo = todo[:limit] if limit else todo
    jobs = jobs or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    print(f"{len(done)} pairs already made, {len(todo)} to make with {jobs} processes", flush=True)
    failed = []
    with Pool(jobs) as pool:
        for i, meta in enumerate(pool.imap_unordered(make_pair, todo, chunksize=4), 1):
            if "error" in meta:
                failed.append(meta["error"])
            if i % 500 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    if failed:
        print(f"{len(failed)} pairs failed (skipped), e.g.:", *failed[:5], sep="\n  ")
    index = [json.loads(m.read_text()) for m in sorted(out.glob("*/*/meta.json"))]
    (out / "pairs.jsonl").write_text("".join(json.dumps(m) + "\n" for m in index))
    print(f"Total: {len(index)} pairs, {sum(m['seconds'] for m in index) / 3600:.1f} h in {out}")
    return index


# ---------------------------------------------------------------- config

def write_config(base, out, batch, epochs, steps, seconds=4.0, min_mean_abs=0.001, grad_clip=1.0, loudness=(0.5, 1.5)):
    """Config of aufr33 with only the training settings changed (its `model` section is kept: the weights load).

    chunk_size: `seconds`, a whole number of STFT hops (else the output is shorter than the input): 176400 samples (4 s).
    loudness: random gain of each stem (dry, other) per chunk: varied SNR (0.5-1.5: about +-9.5 dB). None: off.
    """
    txt = Path(base).read_text()

    def set_value(txt, key, value):
        new, n = re.subn(rf"^(\s+{key}:)[^\n]*$", rf"\g<1> {value}", txt, flags=re.M)
        if n == 0:
            raise KeyError(f"{key} not in {base}")
        return new

    hop = int(re.search(r"^\s+stft_hop_length:\s*(\d+)", txt, flags=re.M).group(1))
    chunk = round(seconds * SR / hop) * hop
    for key, value in [("chunk_size", chunk), ("min_mean_abs", min_mean_abs), ("batch_size", batch),
                       ("grad_clip", grad_clip), ("num_epochs", epochs), ("num_steps", steps)]:
        txt = set_value(txt, key, value)
    txt = re.sub(r"^augmentations:\n(?:[ \t]+[^\n]*\n?|\n)*", "", txt, flags=re.M).rstrip() + "\n"
    if loudness:
        txt += (f"\naugmentations:\n  enable: true\n  loudness: true\n"
                f"  loudness_min: {loudness[0]}\n  loudness_max: {loudness[1]}\n")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(txt)
    print(f"chunk_size {chunk} ({chunk / SR:.2f} s), batch {batch}, {epochs} epochs x {steps} steps -> {out}")
    return Path(out)


def batch_for_memory(gb):
    """Batch size for 4 s chunks on a GPU of `gb` GB (an L40S, 44 GB usable, runs out of memory at 8)."""
    return 1 if gb < 20 else 2 if gb < 32 else 4 if gb < 64 else 8


# ---------------------------------------------------------------- checkpoints

def ckpt_score(path):
    """Validation grade in the name of a checkpoint of ZFTurbo's train.py (-inf if none): SI-SDR, or ViSQOL/PAQM for the
    runs of slurm/train_perceptual.sbatch (higher is better for all)."""
    m = re.search(r"_(?:si_sdr|visqol|neg_paqm)_(-?[\d.]+)\.ckpt$", str(path))
    return float(m.group(1)) if m else float("-inf")


def best_checkpoint(path):
    path = Path(path)
    if path.is_file():
        return path
    ckpts = sorted(path.glob("model_*_ep_*.ckpt"), key=ckpt_score)
    if not ckpts:
        sys.exit(f"No model_*_ep_*.ckpt in {path}")
    return ckpts[-1]


def keep(results, dest, last=False, prune=True):
    """Copies the best checkpoint of `results` (and the last one with `last`) to `dest`, off the scratch.

    prune: deletes the other model_*_ep_* checkpoints of `results` (each holds the optimizer: ~2.7 GB).
    """
    import shutil
    results, dest = Path(results), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(results.glob("model_*_ep_*.ckpt"), key=ckpt_score)
    copies = ([ckpts[-1]] if ckpts else []) + ([results / "last_mel_band_roformer.ckpt"] if last else [])
    for src in copies:
        if not src.exists() or ((dest / src.name).exists() and src.name.startswith("model_")):
            continue
        tmp = dest / (src.name + ".part")
        shutil.copyfile(src, tmp)
        tmp.rename(dest / src.name)
        print(f"kept {src.name} in {dest}", flush=True)
    if ckpts:
        for old in dest.glob("model_*_ep_*.ckpt"):
            if old.name != ckpts[-1].name:
                old.unlink()
        if prune:
            for old in ckpts[:-1]:
                old.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pairs", help="make the (noisy, target) pairs")
    a.add_argument("--source", required=True, help="folder with index.jsonl (see the top)")
    a.add_argument("--out", required=True)
    a.add_argument("--datasets", nargs="+", default=MUSIC)
    a.add_argument("--valid-fraction", type=float, default=0.1)
    a.add_argument("--valid-max", type=int, default=300)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--jobs", type=int, default=None, help="processes (default: SLURM_CPUS_PER_TASK or all CPUs)")
    a.add_argument("--keep-silent", action="store_true", help="also silent clips (target: silence)")
    a.add_argument("--limit", type=int, default=None, help="make at most this many pairs (for a test)")
    a.add_argument("--target", choices=["hx", "x"], default="hx", help="what the model must give back (see the top)")
    c = sub.add_parser("config", help="write the training config")
    c.add_argument("--base", default="weights/aufr33/model_mel_band_roformer_denoise.yaml")
    c.add_argument("--out", required=True)
    c.add_argument("--batch", type=int, default=None, help="default: from the memory of GPU 0")
    c.add_argument("--epochs", type=int, default=50)
    c.add_argument("--steps", type=int, default=1000)
    c.add_argument("--seconds", type=float, default=4.0)
    c.add_argument("--no-loudness", action="store_true")
    k = sub.add_parser("keep", help="copy the best (and last) checkpoint off the scratch, delete the others")
    k.add_argument("--results", required=True)
    k.add_argument("--dest", required=True)
    k.add_argument("--last", action="store_true")
    args = p.parse_args()

    if args.cmd == "pairs":
        prepare_pairs(args.source, args.out, args.datasets, args.valid_fraction, args.valid_max, args.seed, args.jobs,
                      args.keep_silent, args.limit, args.target)
    elif args.cmd == "keep":
        keep(args.results, args.dest, args.last)
    else:
        batch = args.batch
        if batch is None:
            import torch
            batch = batch_for_memory(torch.cuda.get_device_properties(0).total_memory / 1e9)
        write_config(args.base, args.out, batch, args.epochs, args.steps, args.seconds,
                     loudness=None if args.no_loudness else (0.5, 1.5))
