"""ZFTurbo's train.py with a perceptual loss: Mel-Band RoFormer's own loss plus PAQM or ViSQOL, the other to choose.

Run by slurm/train_perceptual.sbatch from the folder of Music-Source-Separation-Training, with the arguments of
train.py. What changes against slurm/train_melband.sbatch:
- the loss: Mel-Band RoFormer's own (L1 of the waveform + L1 of multi-resolution STFTs, as in its forward) plus a
  perceptual term of its output against the target (xdenoise/perceptual.py), scaled to weigh $PAQM_GAMMA (default 1) times
  the first: $PERC = paqm (PAQM's score, default) or visqol (5 - ViSQOL, xdenoise/visqol_torch.py);
- the validation: $SELECT is added to the metrics and chooses the best checkpoint and drives the learning rate:
  visqol (ViSQOL, visqol-python: ~6 s per 10 s clip on a CPU; default with PERC=paqm), neg_paqm (minus PAQM's score,
  on the GPU; default with PERC=visqol) or si_sdr. Checkpoints model_..._<SELECT>_<mean>.ckpt. Give a small
  validation folder (slurm/train_perceptual.sbatch: 64 pairs).
"""
import os
import sys
import time
from pathlib import Path

sys.path[0] = os.getcwd()  # the folder of train.py (its utils/, models/), not ours
sys.path.insert(1, str(Path(__file__).resolve().parent))  # xdenoise/: perceptual.py

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from einops import rearrange  # noqa: E402

import perceptual  # noqa: E402
import train as T  # noqa: E402  (ZFTurbo's)
import valid as V  # noqa: E402

TERM = None  # made in the main process only (the others never train)
PERC = os.environ.get("PERC", "paqm")
SELECT = os.environ.get("SELECT") or ("neg_paqm" if PERC == "visqol" else "visqol")
LOG = {"n": 0, "base": 0.0, "perc": 0.0, "t": time.time()}


def own_loss(m, recon, target):
    """Mel-Band RoFormer's loss (its forward with a target, mel_band_roformer.py at the commit of slurm/setup.sh)."""
    if recon.ndim == 3:
        recon = rearrange(recon, "b s t -> b 1 s t")
    if target.ndim == 3:
        target = rearrange(target, "b s t -> b 1 s t")
    target = target[..., :recon.shape[-1]]
    loss = F.l1_loss(recon, target)
    multi = 0.0
    for ws in m.multi_stft_resolutions_window_sizes:
        kw = dict(n_fft=max(ws, m.multi_stft_n_fft), win_length=ws, return_complex=True,
                  window=m.multi_stft_window_fn(ws, device=recon.device), **m.multi_stft_kwargs)
        multi = multi + F.l1_loss(torch.stft(rearrange(recon, "b n s t -> (b n s) t"), **kw),
                                  torch.stft(rearrange(target, "b n s t -> (b n s) t"), **kw))
    return loss + multi * m.multi_stft_resolution_loss_weight, recon, target


def forward_step(x, y, active_stem_ids, get_internal_loss, model, multi_loss, device_ids):
    global TERM
    if TERM is None:
        make = perceptual.VisqolTerm if PERC == "visqol" else perceptual.PaqmTerm
        TERM = make(gamma=float(os.environ.get("PAQM_GAMMA", "1.0")))
    m = model.module if hasattr(model, "module") else model
    recon = model(x)
    base, recon4, target4 = own_loss(m, recon, y)
    total, p = TERM(base, rearrange(recon4, "b n s t -> (b n) s t"), rearrange(target4, "b n s t -> (b n) s t"))
    if not torch.isfinite(total):  # never expected (PAQM is computed with a faint dither): this step without it
        total = base
    LOG["n"] += 1
    LOG["base"] += float(base.detach())
    LOG["perc"] += float(p.detach())
    if LOG["n"] % 100 == 0:
        name = "5 - ViSQOL" if PERC == "visqol" else "PAQM"
        print(f"[perceptual] last 100 steps: own loss {LOG['base'] / 100:.5f}, {name} {LOG['perc'] / 100:.3f}, "
              f"weight of {name} {TERM.weight:.2e}, {(time.time() - LOG['t']) / 100:.2f} s/step", flush=True)
        LOG.update(base=0.0, perc=0.0, t=time.time())
    return total


get_metrics = V.get_metrics


def get_metrics_visqol(metrics, reference, estimate, mix, device="cpu", k=10):
    out = get_metrics([m for m in metrics if m not in ("visqol", "neg_paqm")], reference, estimate, mix, device=device, k=k)
    if "visqol" in metrics:
        v = perceptual.visqol(reference.mean(axis=0), estimate.mean(axis=0))
        out["visqol"] = v if v == v else 1.0  # a silent clip: the lowest grade, not NaN (the mean would be NaN)
    if "neg_paqm" in metrics:  # higher is better for train.py: minus PAQM's score
        out["neg_paqm"] = -perceptual.paqm_score(reference, estimate, device="cuda" if torch.cuda.is_available() else "cpu")
    return out


parse_args_train = T.parse_args_train


def parse_args(args):
    a = parse_args_train(args)
    a.metrics = list(dict.fromkeys(list(a.metrics) + [SELECT]))
    a.metric_for_scheduler = SELECT
    return a


# Patched in every process: the validation runs in a process of its own (valid.run_parallel_validation, spawn, even on
# one GPU), which imports this file again (as __mp_main__) before it runs: its valid module gets ViSQOL that way.
T.forward_step = forward_step
T.parse_args_train = parse_args
V.get_metrics = get_metrics_visqol

if __name__ == "__main__":  # training: in the main process only
    print(f"[perceptual] Mel-Band RoFormer's loss + {PERC} (gamma {os.environ.get('PAQM_GAMMA', '1.0')}); "
          f"{SELECT} chooses the checkpoint", flush=True)
    sys.argv[0] = "train.py"
    T.train_model(None)
