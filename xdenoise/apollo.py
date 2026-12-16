"""Apollo (Li and Luo, ICASSP 2025), step 2 of the pipeline: restoration of the treble. Setup, inference, fine-tuning.

    python -m xdenoise.apollo setup      # its code (JusperLee/Apollo at a fixed commit) and its released weights
    python -m xdenoise.apollo fit --input hx --pairs <folder of apollo_pairs.py> --out runs/apollo_hx

Apollo restores music at 44.1 kHz; it was released trained against MP3 compression. We fine-tune it on pairs
(input: output of Mel-Band RoFormer, or h * x; target: x) with `paired_apollo.py` (Apollo's network, discriminator and
losses, our pairs). `load()` / `restore()` run a checkpoint (released or fine-tuned) on a clip, in this process.
The code of Apollo is not copied here (MIT license, cloned to third_party/Apollo); our fine-tuned model of the final
pipeline, `weights/apollo_hx/best_model.pth`, is on Hugging Face (`python -m xdenoise.download_weights`).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import SR

ROOT = Path(__file__).resolve().parents[1]
APOLLO = ROOT / "third_party" / "Apollo"  # its code (inference.py, look2hear/)
COMMIT = "e84bcac"
RELEASED = ROOT / "weights" / "apollo_released" / "pytorch_model.bin"
HX = ROOT / "weights" / "apollo_hx" / "best_model.pth"  # fine-tuned on (h * x, x): the model of the final pipeline
SCRIPT = Path(__file__).resolve().parent / "paired_apollo.py"
MODEL = {"sr": 44100, "win": 20, "feature_dim": 256, "layer": 6}  # the released network (16.5 M parameters)

# fine-tuning: 8 segments of 3 s per update, as Apollo was trained (fits an L40S with gradient checkpointing)
FIT = {"segment_seconds": 3.0, "batch": 8, "devices": 1, "checkpointing": True, "lr_g": 1e-4, "lr_d": 1e-4,
       "gan_warmup": 2000, "epoch_segments": 4000, "max_epochs": 100, "patience": 10, "n_val": 128, "num_workers": 8,
       "log_every": 25, "seed": 0}


def setup_code():
    """Apollo's code at COMMIT (only inference.py and look2hear/), cloned if missing."""
    if not (APOLLO / ".git").exists():  # only its code (~300 kB): not the history nor the demo audio (~90 MB)
        APOLLO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/JusperLee/Apollo.git",
                        str(APOLLO)], check=True)
        subprocess.run(["git", "-C", str(APOLLO), "sparse-checkout", "set", "--no-cone", "/inference.py", "/look2hear/"], check=True)
    subprocess.run(["git", "-C", str(APOLLO), "checkout", "-q", COMMIT], check=True)


def released_weights():
    """The weights released by the authors of Apollo (66.5 MB, Hugging Face JusperLee/Apollo), downloaded if missing."""
    if not RELEASED.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download("JusperLee/Apollo", "pytorch_model.bin", local_dir=RELEASED.parent)
    return RELEASED


def setup():
    """Code and released weights of Apollo, where missing."""
    setup_code()
    released_weights()
    print(f"Apollo ready: code in {APOLLO}, released weights {RELEASED}")


def _import():
    """Apollo's network and chunked inference (its code is cloned by setup())."""
    if not (APOLLO / "look2hear").exists():
        setup_code()
    if str(APOLLO) not in sys.path:
        sys.path.insert(0, str(APOLLO))
    from inference import run_model
    from look2hear.models.apollo import Apollo

    return Apollo, run_model


def load(checkpoint=HX, device=None):
    """Apollo's generator with the weights of `checkpoint` (RELEASED, or a best_model.pth of fit), in eval mode."""
    from .paired_apollo import generator_state

    Apollo, _ = _import()
    if Path(checkpoint) == RELEASED:
        released_weights()
    model = Apollo(**MODEL)
    model.load_state_dict(generator_state(checkpoint))
    return model.to(torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))).eval()


def restore(model, x, chunk_seconds=10.0, overlap_seconds=1.0, pad_seconds=1.0):
    """Apollo on a mono clip (numpy, 44.1 kHz): chunks of `chunk_seconds` that overlap, added back (Apollo's inference.py)."""
    _, run_model = _import()
    device = next(model.parameters()).device
    chunk, overlap, pad = (int(s * SR) for s in (chunk_seconds, overlap_seconds, pad_seconds))
    with torch.inference_mode():
        y = run_model(model, torch.from_numpy(np.asarray(x, dtype=np.float32))[None, None], device,
                      chunk_samples=chunk, overlap_samples=overlap, chunk_pad_samples=pad)
    return y[0, 0].numpy()


def fit(input_, pairs, out, init=None, **settings):
    """Fine-tunes Apollo on the manifests of apollo_pairs.py (input `input_`: ft1, ft2 or hx) into `out`, from the
    released weights or from `init` (a best_model.pth of an earlier fine-tuning). Picks up from last.ckpt."""
    pairs, out = Path(pairs), Path(out)
    for s in ("train", "valid"):
        if not (pairs / f"{input_}_{s}.csv").exists():
            sys.exit(f"No {pairs / f'{input_}_{s}.csv'}: run xdenoise.apollo_pairs with --inputs {input_} first")
    _import()
    init = Path(init).resolve() if init else released_weights()
    cfg = {"apollo_dir": str(APOLLO), "out": str(out), "model": MODEL, "init": str(init), "input": input_,
           "train_manifest": str(pairs / f"{input_}_train.csv"), "val_manifest": str(pairs / f"{input_}_valid.csv"),
           **FIT, **settings}
    out.mkdir(parents=True, exist_ok=True)
    (out / "fit.json").write_text(json.dumps(cfg, indent=1))
    t = time.time()
    with open(out / "fit.log", "a") as log:
        run = subprocess.run([sys.executable, "-u", str(SCRIPT), "fit", str(out / "fit.json")], stdout=log, stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f"fit failed, end of {out / 'fit.log'}:\n" + (out / "fit.log").read_text()[-3000:])
    print(f"fine-tuning: {(time.time() - t) / 3600:.2f} h; log in {out / 'fit.log'}", flush=True)


def export(run):
    """best_model.pth of a run stopped before its end, from its best Lightning checkpoint."""
    from .paired_apollo import generator_state

    run = Path(run)
    best = sorted(run.glob("best-*.ckpt"), key=lambda p: p.stat().st_mtime)
    if (run / "best_model.pth").exists() or not best:
        return
    cfg = json.loads((run / "fit.json").read_text())
    prefix = "ema." if cfg.get("ema") else "generator."
    torch.save({"model_name": "Apollo", "state_dict": generator_state(best[-1], prefix), "model_args": cfg["model"],
                "from": best[-1].name, "weights": prefix[:-1]}, run / "best_model.pth")
    print(f"{run}: {best[-1].name} -> best_model.pth")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="code and released weights of Apollo")
    f = sub.add_parser("fit", help="fine-tune Apollo")
    f.add_argument("--input", required=True, choices=["ft1", "ft2", "hx"], help="what Apollo is given")
    f.add_argument("--pairs", required=True, help="folder of xdenoise.apollo_pairs")
    f.add_argument("--out", required=True)
    f.add_argument("--batch", type=int, default=FIT["batch"])
    f.add_argument("--max-epochs", type=int, default=FIT["max_epochs"])
    f.add_argument("--patience", type=int, default=FIT["patience"], help="epochs without a better checkpoint before stopping")
    f.add_argument("--select", choices=["sisdr", "lsd_fc", "visqol", "paqm"], default="sisdr",
                   help="what picks the best checkpoint: SI-SDR of the whole band, or LSD above fc with a guard on the band "
                        "below fc (paired_apollo.py); or ViSQOL, or PAQM (perceptual.py)")
    f.add_argument("--guard-db", type=float, default=0.5, help="with --select lsd_fc: SI-SDR below fc that may be lost")
    f.add_argument("--ema", type=float, default=0.0, help="decay of a moving average of the weights (e.g. 0.999; 0: none)")
    f.add_argument("--val-audio-every", type=int, default=0, help="every this many epochs, 4 validation segments as WAV")
    f.add_argument("--quick", action="store_true", help="2 epochs of 16 segments: checks the whole chain")
    f.add_argument("--init", help="start from this best_model.pth (an earlier fine-tuning) instead of the released weights")
    f.add_argument("--paqm-gamma", type=float, default=0.0, help="PAQM added to the generator's loss, weighing this times the rest (0: none)")
    f.add_argument("--visqol-gamma", type=float, default=0.0, help="5 - ViSQOL added the same way (0: none)")
    e = sub.add_parser("export", help="best_model.pth of runs stopped before their end")
    e.add_argument("runs", nargs="+")
    args = p.parse_args()
    if args.cmd == "setup":
        setup()
    elif args.cmd == "export":
        for r in args.runs:
            export(r)
    else:
        extra = {"batch": args.batch, "max_epochs": args.max_epochs, "patience": args.patience, "select": args.select,
                 "guard_db": args.guard_db, "ema": args.ema, "val_audio_every": args.val_audio_every, "paqm_gamma": args.paqm_gamma,
                 "visqol_gamma": args.visqol_gamma}
        if args.quick:
            extra.update(epoch_segments=16, max_epochs=2, n_val=8, gan_warmup=2, log_every=1)
        fit(args.input, args.pairs, args.out, init=args.init, **extra)
