"""A2SB (NVIDIA, 2025: bandwidth extension of music at 44.1 kHz) as it is released, on our clips.

A2SB fills the bins of the STFT above a cut with a diffusion model (a Schrödinger bridge, two checkpoints of 2.3 GB,
one per half of the diffusion), and gives back the bins below it as they are. It runs in its own environment
(its config parser needs jsonargparse < 4.52), on a GPU: about 1 min per 10 s clip on an RTX 3080, less on an L40S.

    setup()                      its code at a fixed commit, its environment and its weights (once; 4.6 GB to download)
    predict(jobs, out)           A2SB on WAV files, each cut at its own frequency, in one run (weights loaded once)
    manifest(...), fit(...)      fine-tuning on our pairs (a2sb_train.py; see `python -m xdenoise.a2sb -h`, slurm/train_a2sb.sbatch)

Setup once, where there is internet:  python -m xdenoise.a2sb setup   (slurm/setup.sh does it with the rest)
License of A2SB (code and weights): NVIDIA non-commercial, research only.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
A2SB = ROOT / "third_party/diffusion-audio-restoration"  # its code and environment (.venv)
COMMIT = "02ddff0"  # fixed commit of NVIDIA/diffusion-audio-restoration
CKPT = [ROOT / f"weights/A2SB/ckpt/A2SB_twosplit_{t}_release.ckpt" for t in ("0.0_0.5", "0.5_1.0")]
DRIVER = Path(__file__).resolve().parent / "a2sb_driver.py"
TRAIN = Path(__file__).resolve().parent / "a2sb_train.py"
SPLITS = {"0.0_0.5": (0.0, 0.5), "0.5_1.0": (0.5, 1.0)}  # the two halves of the diffusion, one network each
# fine-tuning of one half (a2sb_train.py). A2SB's own fine-tuning: 16 GPUs x 4 segments, lr 8e-5; here 1 GPU x 2
# segments x 8 accumulated (16 per update), lr 2e-5 (a smaller batch, and we start from a trained network)
FIT = {"batch": 2, "accumulate": 8, "lr": 2e-5, "max_steps": 3000, "val_every": 250, "n_val": 64, "cut": [0.3, 1.5],
       "precision": "bf16-mixed", "num_workers": 7, "log_every": 10, "seed": 0}
PYTHON = A2SB / ".venv/bin/python"

# its dependencies; torch and torchaudio apart, see setup()
DEPS = ["lightning", "jsonargparse[signatures]<4.52", "librosa", "soundfile", "scipy", "numpy", "matplotlib", "einops",
        "rotary-embedding-torch", "pyyaml", "tqdm", "moviepy<2", "torchlibrosa", "scikit-image"]


def ready():
    return PYTHON.exists() and all(c.exists() for c in CKPT)


def setup():
    """Its code, its environment and its weights, where they are missing. Run it where there is internet (on Kuma: the
    login node)."""
    if not (A2SB / ".git").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/NVIDIA/diffusion-audio-restoration.git", str(A2SB)], check=True)
    subprocess.run(["git", "-C", str(A2SB), "checkout", "-q", COMMIT], check=True)
    if not PYTHON.exists():
        uv = ["uv", "pip", "install", "-q", "--python", str(PYTHON)]
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(A2SB / ".venv")], check=True)
        if sys.platform == "linux":
            # built for CUDA 12.6, as in pyproject.toml: the driver of Kuma runs CUDA 12.6 at most, torch from PyPI
            # is built for CUDA 13. Same versions as the project's environment (uv takes them from its cache).
            subprocess.run(uv + ["--index-url", "https://download.pytorch.org/whl/cu126", "torch==2.14.1", "torchaudio==2.11.0"],
                           check=True)
            subprocess.run(uv + DEPS, check=True)
        else:  # as in the first tests
            subprocess.run(uv + ["torch==2.15.0"] + DEPS, check=True)
            subprocess.run(uv + ["--no-deps", "torchaudio==2.11.1"], check=True)  # no torchaudio release for torch 2.15
        subprocess.run(uv + ["--no-deps", "ssr_eval==0.0.7"], check=True)
    from huggingface_hub import hf_hub_download

    for c in CKPT:
        hf_hub_download("nvidia/audio_to_audio_schrodinger_bridge", f"ckpt/{c.name}", local_dir=c.parents[1])
    check = subprocess.run([str(PYTHON), "-c", "import torch, lightning; print(f'torch {torch.__version__}, CUDA {torch.version.cuda}')"],
                           capture_output=True, text=True, check=True)
    print(f"A2SB ready in {A2SB} ({check.stdout.strip()})")


def predict(jobs, out, steps=50, batch=1, config=None, ckpts=None, init=None, t0=1.0):
    """A2SB on WAV files at 44.1 kHz, each cut at its own frequency: `jobs` maps an output name to (input WAV, cut in Hz).
    Outputs in out/<name>/recon.wav; those already there are not made again. One run for all (its weights loaded once).
    `batch`: windows of 3 s at a time (1 on 10 GB of GPU, 4 fits in 48 GB). `config`: more settings for A2SB (tests).
    `ckpts`: the two networks (first and second half of the diffusion), default the released ones.
    `init` ({name: WAV of a first estimate, same length and scale as the input}) and `t0`: the diffusion starts at t0
    from the estimate instead of at 1 from noise above the cut (a2sb_driver.py)."""
    todo = {k: (Path(f), int(round(c))) for k, (f, c) in jobs.items() if not (out / k / "recon.wav").exists()}
    if not todo:
        return
    if not ready():
        raise RuntimeError("A2SB is not set up: run `python -m xdenoise.a2sb setup` (on Kuma: on the login node)")
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((A2SB / "configs/inference_files_upsampling.yaml").read_text())
    cfg["data"]["predict_filelist"] = [{"filepath": str(f.resolve()), "output_subdir": k} for k, (f, _) in todo.items()]
    cfg["model"] = {"pretrained_checkpoints": [str(Path(c).resolve()) for c in (ckpts or CKPT)], "predict_n_steps": steps, "predict_batch_size": batch,
                    "predict_output_dir": str(out.resolve())}
    cfg["trainer"] = {"strategy": "auto", "plugins": None}  # one GPU, not its SLURM settings
    cfg["checkpoint_callback"] = {"dirpath": str(out.resolve())}
    for k, v in (config or {}).items():  # "a.b.c": value
        *path, last = k.split(".")
        d = cfg
        for p in path:
            d = d.setdefault(p, {})
        d[last] = v
    (out / "a2sb.yaml").write_text(yaml.safe_dump(cfg))
    (out / "cutoffs.json").write_text(json.dumps({k: c for k, (_, c) in todo.items()}))
    env = os.environ | {"A2SB_CUTOFFS": str((out / "cutoffs.json").resolve()),  # read by the driver: the cut of each file
                        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",  # its checkpoints hold more than weights: torch >= 2.6 refuses them
                        "MPLBACKEND": "Agg"}
    env.pop("A2SB_INIT", None)
    if init is not None:  # start from an estimate (read by the driver)
        (out / "init.json").write_text(json.dumps({k: str(Path(init[k]).resolve()) for k in todo}))
        env |= {"A2SB_INIT": str((out / "init.json").resolve()), "A2SB_T0": str(float(t0))}
    env.pop("PYTHONPATH", None)  # its utils.py, not ours
    t = time.time()
    with open(out / "a2sb.log", "w") as log:  # its progress bars
        run = subprocess.run([str(PYTHON), str(DRIVER), "predict", "-c", "configs/ensemble_2split_sampling.yaml", "-c", str((out / "a2sb.yaml").resolve())],
                             cwd=A2SB, stdout=log, stderr=subprocess.STDOUT, env=env)
    missing = [k for k in todo if not (out / k / "recon.wav").exists()]
    if run.returncode or missing:
        raise RuntimeError(f"A2SB failed ({len(missing)} outputs missing), end of {out / 'a2sb.log'}:\n" + (out / "a2sb.log").read_text()[-3000:])
    print(f"A2SB: {len(todo)} clips in {time.time() - t:.0f} s ({(time.time() - t) / len(todo):.0f} s per clip)", flush=True)


def manifest(apollo_pairs, pairs, out):
    """train.csv and valid.csv of the fine-tuning (input: ft2's output, target: x, length, fc of the beam), from the
    pairs of apollo_pairs.py (--inputs ft2) and the cutoffs in the pairs of ft2 (meta.json)."""
    import csv

    import soundfile as sf

    apollo_pairs, pairs, out = Path(apollo_pairs), Path(pairs), Path(out)
    sel = json.loads((apollo_pairs / "selection.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid"):
        rows = []
        for folder in sel[split]:
            x, y = (apollo_pairs / v / split / f"{Path(folder).name}.wav" for v in ("x", "ft2"))
            if x.exists() and y.exists():
                fc = json.loads((pairs / folder / "meta.json").read_text())["fc"]
                rows.append({"input": y.resolve(), "target": x.resolve(), "frames": min(sf.info(x).frames, sf.info(y).frames), "fc": fc})
        if len(rows) < len(sel[split]):
            print(f"[attention] {split}: {len(sel[split]) - len(rows)} clips without ft2's output or x (apollo_pairs.py not done?)")
        with open(out / f"{split}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["input", "target", "frames", "fc"])
            w.writeheader()
            w.writerows(rows)
        print(f"{split}: {len(rows)} pairs, {sum(r['frames'] for r in rows) / 44100 / 3600:.1f} h -> {out / f'{split}.csv'}")


def fit(split, manifests, run, export, **settings):
    """Fine-tunes the network of one half of the diffusion (`split`: "0.0_0.5" or "0.5_1.0") from its released weights,
    in `run` (Lightning checkpoints: large, put it on the scratch); the best network is written to `export`."""
    if not ready():
        raise RuntimeError("A2SB is not set up: run `python -m xdenoise.a2sb setup` (on Kuma: on the login node)")
    run = Path(run).resolve()  # A2SB runs from its own folder
    run.mkdir(parents=True, exist_ok=True)
    cfg = {"out": str(run.resolve()), "export": str(Path(export).resolve()), "t_range": SPLITS[split],
           "init": str(CKPT[list(SPLITS).index(split)]), "train_manifest": str((Path(manifests) / "train.csv").resolve()),
           "val_manifest": str((Path(manifests) / "valid.csv").resolve()), **FIT, **settings}
    (run / "fit.json").write_text(json.dumps(cfg, indent=1))
    env = os.environ | {"PYTHONUNBUFFERED": "1", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "MPLBACKEND": "Agg"}
    env.pop("PYTHONPATH", None)
    t = time.time()
    with open(run / "fit.log", "a") as log:
        r = subprocess.run([str(PYTHON), str(TRAIN), str(run / "fit.json")], cwd=A2SB, stdout=log, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        raise RuntimeError(f"A2SB fine-tuning failed, end of {run / 'fit.log'}:\n" + (run / "fit.log").read_text()[-3000:])
    print(f"fine-tuning of {split}: {(time.time() - t) / 3600:.2f} h; log in {run / 'fit.log'}", flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("setup", help="code, environment and weights of A2SB")
    m = sub.add_parser("manifest", help="manifests of the fine-tuning, from the pairs of apollo_pairs.py")
    m.add_argument("--apollo-pairs", required=True)
    m.add_argument("--pairs", required=True, help="the pairs of ft2 (for the cutoff fc of each clip)")
    m.add_argument("--out", required=True)
    f = sub.add_parser("fit", help="fine-tune one half of A2SB")
    f.add_argument("--split", required=True, choices=list(SPLITS))
    f.add_argument("--manifests", required=True, help="folder of train.csv and valid.csv (manifest)")
    f.add_argument("--run", required=True, help="folder of the run (Lightning checkpoints, ~7 GB each: scratch)")
    f.add_argument("--export", required=True, help="the best network, as a released checkpoint (2.3 GB)")
    f.add_argument("--batch", type=int, default=FIT["batch"])
    f.add_argument("--max-steps", type=int, default=FIT["max_steps"])
    f.add_argument("--quick", action="store_true", help="20 updates of 2 segments, validation on 4: checks the whole chain")
    args = p.parse_args()
    if args.cmd in (None, "setup"):
        setup()
    elif args.cmd == "manifest":
        manifest(args.apollo_pairs, args.pairs, args.out)
    else:
        extra = {"batch": args.batch, "max_steps": args.max_steps}
        if args.quick:
            extra.update(max_steps=20, accumulate=1, val_every=10, n_val=4, log_every=1)
        fit(args.split, args.manifests, args.run, args.export, **extra)
