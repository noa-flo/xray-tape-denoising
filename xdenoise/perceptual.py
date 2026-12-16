"""Perceptual measures for the fine-tunings with a perceptual loss (slurm/train_perceptual.sbatch, Apollo: --paqm-gamma): PAQM or ViSQOL as a loss, the other to choose.

- PAQM (Beerends & Stemerdink 1992), torchpaqm (bvm810/torchpaqm): a model of hearing (Bark spectrum, outer-to-inner
  ear transfer, masking in time and frequency, compressed loudness); the score is the distance between the internal
  representations of the output and of the target (0: same; lower is better). Written with torch operations only, so it
  is differentiable: used as a term of the loss, as in AERO + PAQM for bandwidth extension of music (2026).
- ViSQOL v3 audio mode (Google), visqol-python (a pure Python port): MOS-LQO from 1 to 5 (higher is better), from NSIM
  similarities of gammatone spectrogram patches mapped by a support vector regression trained on listening tests.
  visqol() is the reference (visqol-python, with its alignments). As a loss: xdenoise/visqol_torch.py, the same computation
  in torch with the alignments left out (our outputs are aligned with their target), equal to visqol-python's to 4
  decimals when visqol-python compares the same frames; VisqolTerm adds 5 - MOS to the loss.
The measure that chooses the checkpoint is never the one in the loss (so that the choice is not made by the measure
being optimised): ViSQOL for the PAQM runs, PAQM for the ViSQOL runs (paqm_score).

Install (both in the project's environment and in Apollo's): torchpaqm --no-deps (it would pull torchaudio, used
only by its dataset class: replaced here by an empty module if missing) and visqol-python.
"""
import sys
import types

import numpy as np
import torch

SR = 44100


def _torchpaqm():
    try:
        import torchaudio  # noqa: F401
    except ImportError:
        sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
    from torchpaqm import PAQM, SpectrumAnalyzer

    return PAQM, SpectrumAnalyzer


class _Term:
    """A perceptual measure as a loss term: __call__(base, out, target) returns (total, q), total = base + gamma * w * q,
    w set so that gamma * w * q has the size of base: w = mean(base) / mean(q) over the last updates (moving averages,
    no gradient). gamma = 1: the perceptual term weighs as much as the loss it is added to, whatever their scales."""

    def __init__(self, gamma=1.0, decay=0.99):
        self.gamma, self.decay = gamma, decay
        self.m_base = self.m_q = None

    def measure(self, out, target):  # (B, C, T) -> scalar tensor, lower is better
        raise NotImplementedError

    @property
    def weight(self):
        return self.gamma * self.m_base / self.m_q if self.m_q else 0.0

    def __call__(self, base, out, target):
        if out.ndim == 2:
            out, target = out[:, None], target[:, None]
        n = min(out.shape[-1], target.shape[-1])
        q = self.measure(out[..., :n], target[..., :n])
        b, v = float(base.detach()), float(q.detach())
        if not np.isfinite(v):  # never: the update goes on without the perceptual term
            return base, q.detach()
        if np.isfinite(b) and v > 0:
            self.m_base = b if self.m_base is None else self.decay * self.m_base + (1 - self.decay) * b
            self.m_q = v if self.m_q is None else self.decay * self.m_q + (1 - self.decay) * v
        return base + self.weight * q, q


class PaqmTerm(_Term):
    """PAQM of out against target ([B, T] or [B, C, T] at 44.1 kHz), in float32 outside of autocast."""

    def __init__(self, gamma=1.0, decay=0.99):
        super().__init__(gamma, decay)
        PAQM, SpectrumAnalyzer = _torchpaqm()
        self.PAQM, self.analyzer = PAQM, SpectrumAnalyzer(fs=SR)

    def scores(self, out, target, dither=1e-4):
        """PAQM's score per item (B,), with the same faint noise (`dither`: about -80 dB re. full scale) added to both:
        PAQM takes logarithms and fractional powers of the power spectrum, whose gradient is infinite where a band is
        silent (exact zeros: silent passages, digital silence), and one such band turns all the weights into NaN."""
        if out.ndim == 2:
            out, target = out[:, None], target[:, None]
        n = min(out.shape[-1], target.shape[-1])
        with torch.autocast(device_type=out.device.type, enabled=False):
            out, target = out[..., :n].float(), target[..., :n].float()
            d = dither * torch.randn_like(target)
            s = self.PAQM(out + d, target + d, analyzer=self.analyzer).score
        return torch.nan_to_num(s, nan=0.0, posinf=0.0).reshape(len(out), -1).mean(dim=1)

    def measure(self, out, target):
        return self.scores(out, target).mean()

    paqm = measure  # the name of earlier runs


class VisqolTerm(_Term):
    """5 - ViSQOL (xdenoise/visqol_torch.py, MOS before the clip to [1, 5] so that the gradient never stops) of each channel
    of out against target ([B, C, T] at 44.1 kHz), mean over the items whose target is not silent (RMS > 1e-4)."""

    def __init__(self, gamma=1.0, decay=0.99):
        super().__init__(gamma, decay)
        try:
            from . import visqol_torch
        except ImportError:  # run as a script of this folder
            import visqol_torch

        self.net = visqol_torch.Visqol(SR)

    def measure(self, out, target):
        self.net = self.net.to(out.device)
        out, target = out.reshape(-1, out.shape[-1]), target.reshape(-1, target.shape[-1])
        raw, _ = self.net(out, target)
        keep = (target.float().pow(2).mean(dim=-1).sqrt() > 1e-4).float()
        return ((5.0 - raw) * keep).sum() / keep.sum().clamp_min(1.0)


_PAQM = {}


def paqm_score(ref, out, sr=SR, device=None):
    """PAQM's score (lower is better) of out against ref (numpy arrays [T] or [C, T] at 44.1 kHz), for the validation."""
    assert sr == SR, "PAQM's spectrum analyser is set for 44.1 kHz"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if "term" not in _PAQM:
        _PAQM["term"] = PaqmTerm()
    r = torch.as_tensor(np.asarray(ref, dtype=np.float32), device=device)
    o = torch.as_tensor(np.asarray(out, dtype=np.float32), device=device)
    r, o = r.reshape(1, -1, r.shape[-1]), o.reshape(1, -1, o.shape[-1])
    with torch.no_grad():
        torch.manual_seed(0)
        return float(_PAQM["term"].scores(o, r).mean())


_VISQOL = {}


def visqol(ref, out, sr=SR):
    """ViSQOL v3 audio mode (MOS-LQO, 1 to 5) of out against ref (mono numpy arrays at `sr`), at 48 kHz as it expects."""
    from math import gcd

    from scipy.signal import resample_poly

    if "api" not in _VISQOL:
        import logging

        from visqol import VisqolApi

        logging.getLogger("visqol").setLevel(logging.ERROR)
        api = VisqolApi()
        api.create(mode="audio")
        _VISQOL["api"] = api
    n = min(len(ref), len(out))
    g = gcd(48000, sr)
    up = lambda y: resample_poly(np.asarray(y[:n], dtype=np.float64), 48000 // g, sr // g)  # noqa: E731
    r, o = up(ref), up(out)
    if not np.any(r) or not np.any(o):
        return float("nan")
    return float(_VISQOL["api"].measure_from_arrays(r, o, 48000).moslqo)
