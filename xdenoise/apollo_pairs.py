"""
Pairs to fine-tune Apollo after our denoisers: input = ft1 or ft2's output on the noisy clip, or h * x; target = x.

    python -m xdenoise.apollo_pairs --pairs <pairs_x> --pairs-hx <pairs> --out <apollo_pairs> --inputs ft1 ft2 hx

From the pairs of ft2 (`python -m xdenoise.pairs pairs --target x`): their noisy clip (dry + other) and their target x (the clean clip
as the simulator reads it, at the level h * x has in the noisy clip). The same clips, the same split:
- train: MAX_TRAIN clips drawn among the train pairs (all of them would take a day of Mel-Band RoFormer per model);
- valid: the 300 validation pairs (no model was trained on their tracks; they chose the checkpoints of ft1 and ft2).
The test tracks stay out: xdenoise.evaluate grades on them.
Inputs, all at the level of the noisy clip:
- ft1, ft2: the fine-tuned Mel-Band RoFormer (weights/ft1.pt, weights/ft2.pt) on the noisy clip;
- hx: h * x, the dry target of the pairs of ft1 (--pairs-hx), scaled to the level of the pairs of ft2: what a perfect
  ft1 would give. Apollo fine-tuned on it is the best Apollo can do after a denoiser that gives back h * x.
Caveat: ft1 and ft2 were trained on the train clips, so their outputs there are a little better than on new music.
Output in --out: x/, ft1/, ft2/, hx/ (<split>/<pair>.wav, float32 mono 44.1 kHz), selection.json (the clips),
<input>_train.csv and <input>_valid.csv (manifests of paired_apollo.py, with the cutoff fc of each clip's beam).
Stopped: run it again, it continues. --reuse <another out>: its files of the same clips are linked, not made again.
Several jobs can run at once with different --inputs (same --out, same --seed and --max-train: same clips).
"""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from . import SR

INPUTS = ["ft1", "ft2", "hx"]


def write(path, y):
    """Writes a float32 WAV atomically (a job stopped while writing leaves no half file)."""
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.wav")
    sf.write(tmp, np.asarray(y, dtype=np.float32), SR, subtype="FLOAT")
    tmp.rename(path)


def read_pair(folder):
    """(noisy, target) of a pair of xdenoise.pairs, mono."""
    import soundfile as sf
    dry, other = (sf.read(folder / f"{s}.wav", dtype="float64", always_2d=True)[0].mean(axis=1) for s in ("dry", "other"))
    return dry + other, dry


def select(pairs, max_train, seed):
    """{"train": [...], "valid": [...]}: folders (relative to pairs) of the clips, the same for every job."""
    index = [json.loads(line) for line in (pairs / "pairs.jsonl").read_text().splitlines() if line.strip()]
    train = sorted(m["folder"] for m in index if m["split"] == "train" and not m.get("silent"))
    valid = sorted(m["folder"] for m in index if m["split"] == "valid" and not m.get("silent"))
    if max_train and len(train) > max_train:
        train = sorted(random.Random(seed).sample(train, max_train))
    return {"train": train, "valid": valid}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", required=True, help="pairs of ft2 (xdenoise.pairs pairs --target x)")
    p.add_argument("--pairs-hx", help="pairs of ft1 (target h * x, same split): needed for --inputs hx")
    p.add_argument("--weights", default="weights", help="folder of ft1.pt and ft2.pt (python -m xdenoise.download_weights)")
    p.add_argument("--out", required=True)
    p.add_argument("--inputs", nargs="+", default=INPUTS, choices=INPUTS)
    p.add_argument("--max-train", type=int, default=6000, help="train clips (0: all)")
    p.add_argument("--batch", type=int, default=16, help="chunks of Mel-Band RoFormer at a time")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reuse", help="another --out of this script: its x/ and inputs of the same clips are linked here")
    args = p.parse_args()

    pairs, out = Path(args.pairs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = select(pairs, args.max_train, args.seed)
    settings = {"pairs": str(pairs.resolve()), "max_train": args.max_train, "seed": args.seed}
    if (out / "selection.json").exists():
        old = json.loads((out / "selection.json").read_text())
        if old["settings"] != settings:
            sys.exit(f"{out} was made with other settings:\n  before: {old['settings']}\n  now:    {settings}\nUse another --out.")
        sel = {s: old[s] for s in ("train", "valid")}
    else:
        (out / "selection.json").write_text(json.dumps({"settings": settings, **sel}, indent=1))
    clips = [(s, f) for s in ("train", "valid") for f in sel[s]]
    print(f"{len(sel['train'])} train and {len(sel['valid'])} valid clips; inputs: {', '.join(args.inputs)}", flush=True)
    if "hx" in args.inputs and not args.pairs_hx:
        sys.exit("--inputs hx needs --pairs-hx (the pairs of ft1)")

    target = lambda s, f: out / "x" / s / f"{Path(f).name}.wav"  # noqa: E731
    path = lambda i, s, f: out / i / s / f"{Path(f).name}.wav"  # noqa: E731

    if args.reuse:  # the same pairs (same --pairs), made before for fewer clips: hard links, no copy
        old, linked = Path(args.reuse), 0
        for s, f in clips:
            for v in ["x", *args.inputs]:
                dst = out / v / s / f"{Path(f).name}.wav"
                src = old / v / s / f"{Path(f).name}.wav"
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, dst)
                    linked += 1
        print(f"{linked} files linked from {old}", flush=True)

    # targets, and h * x (CPU)
    for k, (s, f) in enumerate(clips, 1):
        need_x, need_hx = not target(s, f).exists(), "hx" in args.inputs and not path("hx", s, f).exists()
        if need_x or need_hx:
            noisy, x = read_pair(pairs / f)
            if need_x:
                write(target(s, f), x)
            if need_hx and not (Path(args.pairs_hx) / f / "meta.json").exists():
                need_hx = False  # failed when the pairs of ft1 were made: left out of the manifests of hx
            if need_hx:
                noisy_h, hx = read_pair(Path(args.pairs_hx) / f)  # the same clip, with another gain
                n = min(len(noisy), len(noisy_h))
                c = float(noisy[:n] @ noisy_h[:n]) / max(float(noisy_h[:n] @ noisy_h[:n]), 1e-30)
                write(path("hx", s, f), c * np.pad(hx, (0, max(0, len(noisy) - len(hx))))[:len(noisy)])
        if k % 1000 == 0 or k == len(clips):
            print(f"  targets{' and h * x' if 'hx' in args.inputs else ''}: {k}/{len(clips)}", flush=True)

    # ft1, ft2 (GPU)
    models = [m for m in args.inputs if m != "hx"]
    if models:
        import torch

        from . import melband

        for m in models:
            todo = [(s, f) for s, f in clips if not path(m, s, f).exists()]
            print(f"{m}: {len(clips) - len(todo)} clips already done, {len(todo)} to do", flush=True)
            if not todo:
                continue
            model, chunk = melband.load(Path(args.weights) / f"{m}.pt")
            chunk = melband.CHUNK[m]
            for k, (s, f) in enumerate(todo, 1):
                noisy, _ = read_pair(pairs / f)
                with torch.no_grad():
                    y = melband.denoise(model, noisy, chunk, overlap=4, batch_size=args.batch)
                write(path(m, s, f), y)
                if k % 500 == 0 or k == len(todo):
                    print(f"  {m}: {k}/{len(todo)}", flush=True)
            del model
            torch.cuda.empty_cache()

    # manifests of paired_apollo.py (gains 1: input and target are at the same level)
    import soundfile as sf
    for i in args.inputs:
        for s in ("train", "valid"):
            with open(out / f"{i}_{s}.csv", "w", newline="") as fcsv:
                w = csv.DictWriter(fcsv, ["input", "target", "input_gain", "target_gain", "frames", "fc"])
                w.writeheader()
                for f in sel[s]:
                    if not path(i, s, f).exists():
                        print(f"  [attention] no {path(i, s, f)}: left out", flush=True)
                        continue
                    frames = min(sf.info(path(i, s, f)).frames, sf.info(target(s, f)).frames)
                    fc = json.loads((pairs / f / "meta.json").read_text())["fc"]  # cutoff of the beam (Hz)
                    w.writerow({"input": path(i, s, f).resolve(), "target": target(s, f).resolve(), "input_gain": 1.0, "target_gain": 1.0,
                                "frames": frames, "fc": fc})
        hours = sum(sf.info(path(i, "train", f)).frames for f in sel["train"] if path(i, "train", f).exists()) / SR / 3600
        print(f"{i}: {out / f'{i}_train.csv'} ({hours:.1f} h), {out / f'{i}_valid.csv'}", flush=True)


if __name__ == "__main__":
    main()
