"""ViSQOL v3 (audio mode) in PyTorch, differentiable: as a loss (slurm/train_perceptual.sbatch).

The steps of visqol-python (a port of Google's ViSQOL v3.3), audio mode, written with torch operations:
1. both signals at 48 kHz (exact band-limited resampling through the FFT); the degraded one scaled to the RMS of the
   reference (scale_to_match_sound_pressure_level);
2. gammatone spectrogram: frames of 80 ms (hop 20 ms), Hann window, 32 ERB bands from 50 Hz to 24 kHz, each frame
   filtered from a zero state (as visqol resets the IIR filters at each frame), RMS per band. Filtering a frame from a
   zero state is exactly convolving it with the impulse response of the 4-stage filter truncated to the frame length:
   done with FFTs, the impulse responses computed once from visqol's own coefficients (make_erb_filters);
3. dB (10 log10 of the RMS), floors (-45 dB absolute, 45 dB under the frame's loudest band of either signal), minus the
   global minimum;
4. patches of 30 frames, every 30 frames from the 15th (ImagePatchCreator);
5. NSIM of each patch pair (3x3 Gaussian window, replicated edges; C1 = 1e-4, C3 = 4.5e-4), mean over time per band;
6. fvnsim: mean over patches per band; MOS = the nu-SVR of visqol (RBF kernel, its 317 support vectors) on fvnsim,
   clipped to [1, 5].

What differs from ViSQOL: the discrete choices are left out, as max-pooling or ReLU would be in a network: no global
alignment, no search of the best degraded patch for each reference patch, no fine realignment (the degraded patch is
taken at the same frames as the reference one). Our outputs are time-aligned with their target, so these choices
would pick the same frames. The floors (max) and the clip are subdifferentiable. forward() returns the MOS before the
clip (`raw`, for the gradient: the clip would stop it under 1) and after it (`mos`, the grade).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SR = 48000
NUM_BANDS, MIN_FREQ, PATCH = 32, 50.0, 30
WIN = round(SR * 0.08)  # 3840 samples
HOP = int(WIN * 0.25)  # 960
GAUSS = [[0.0113033910173052, 0.0838251475442633, 0.0113033910173052],
         [0.0838251475442633, 0.619485845753726, 0.0838251475442633],
         [0.0113033910173052, 0.0838251475442633, 0.0113033910173052]]
C1, C3 = 1e-4, 4.5e-4


def _impulse_responses():
    """(32, WIN) impulse responses of visqol's gammatone bands (lowest band first), from its coefficients."""
    from scipy.signal import lfilter
    from visqol.gammatone import make_erb_filters

    fc = make_erb_filters(SR, NUM_BANDS, MIN_FREQ, SR / 2.0).filter_coeffs[:, ::-1]  # as GammatoneSpectrogramBuilder
    A0, A11, A12, A13, A14, A2, B0, B1, B2, gain = fc
    imp = np.zeros(WIN)
    imp[0] = 1.0
    h = np.empty((NUM_BANDS, WIN))
    for b in range(NUM_BANDS):
        y = imp
        for num in ([A0[b] / gain[b], A11[b] / gain[b], A2[b] / gain[b]], [A0[b], A12[b], A2[b]],
                    [A0[b], A13[b], A2[b]], [A0[b], A14[b], A2[b]]):
            y = lfilter(num, [B0[b], B1[b], B2[b]], y)
        h[b] = y
    return h  # row order as visqol's spectrogram rows (its flipped filter bank)


def _svr():
    """Support vectors (n, 32), their coefficients (n,), gamma and rho of visqol's nu-SVR (libsvm text model)."""
    from pathlib import Path

    import visqol

    path = Path(visqol.__file__).parent / "model" / "libsvm_nu_svr_model.txt"
    gamma = rho = None
    sv, coef = [], []
    lines = path.read_text().splitlines()
    i = 0
    while lines[i].strip() != "SV":
        k, *v = lines[i].split()
        if k == "gamma":
            gamma = float(v[0])
        elif k == "rho":
            rho = float(v[0])
        i += 1
    for line in lines[i + 1:]:
        if not line.strip():
            continue
        parts = line.split()
        coef.append(float(parts[0]))
        x = np.zeros(NUM_BANDS)
        for p in parts[1:]:
            j, val = p.split(":")
            x[int(j) - 1] = float(val)
        sv.append(x)
    return np.array(sv), np.array(coef), gamma, rho


def _band_rms(X, Hb):
    """RMS over the frame of each band's output: X (B, F, WIN + 1) spectra of the frames, Hb (k, WIN + 1) of the bands."""
    y = torch.fft.irfft(X[:, :, None, :] * Hb[None, None], n=2 * WIN, dim=-1)[..., :WIN]  # (B, F, k, WIN)
    return torch.sqrt(torch.mean(y * y, dim=-1).clamp_min(1e-20))


def _resample(x, sr_in):
    """x (B, T) at sr_in to 48 kHz, band-limited through the FFT (differentiable)."""
    if sr_in == SR:
        return x
    n_in = x.shape[-1]
    n_out = int(round(n_in * SR / sr_in))
    X = torch.fft.rfft(x, dim=-1)
    Y = torch.zeros(*x.shape[:-1], n_out // 2 + 1, dtype=X.dtype, device=x.device)
    m = min(X.shape[-1], Y.shape[-1])
    Y[..., :m] = X[..., :m]
    return torch.fft.irfft(Y, n=n_out, dim=-1) * (n_out / n_in)


class Visqol(torch.nn.Module):
    """ViSQOL v3 audio mode of `deg` against `ref` ((B, T) at `sr`): returns (raw, mos), each (B,)."""

    def __init__(self, sr=44100, band_chunk=8):
        super().__init__()
        self.sr, self.band_chunk = sr, band_chunk
        h = torch.tensor(_impulse_responses(), dtype=torch.float32)
        self.register_buffer("H", torch.fft.rfft(h, n=2 * WIN, dim=-1))  # (32, WIN + 1)
        n = torch.arange(WIN, dtype=torch.float32)
        self.register_buffer("hann", 0.5 - 0.5 * torch.cos(2 * torch.pi * n / (WIN - 1)))
        self.register_buffer("gauss", torch.tensor(GAUSS, dtype=torch.float32)[None, None])
        sv, coef, gamma, rho = _svr()
        self.register_buffer("sv", torch.tensor(sv, dtype=torch.float32))
        self.register_buffer("coef", torch.tensor(coef, dtype=torch.float32))
        self.gamma, self.rho = gamma, rho

    def spectrogram(self, x):
        """(B, T) at 48 kHz -> RMS per band and frame (B, 32, frames)."""
        frames = x.unfold(-1, WIN, HOP) * self.hann  # (B, F, WIN)
        X = torch.fft.rfft(frames, n=2 * WIN, dim=-1)  # (B, F, WIN + 1)
        out = []
        for b0 in range(0, NUM_BANDS, self.band_chunk):  # recomputed in the backward pass instead of kept (memory)
            Hb = self.H[b0:b0 + self.band_chunk]  # (k, WIN + 1)
            if torch.is_grad_enabled() and X.requires_grad:
                out.append(checkpoint(_band_rms, X, Hb, use_reentrant=False))
            else:
                out.append(_band_rms(X, Hb))
        return torch.cat(out, dim=-1).transpose(1, 2)  # (B, 32, F)

    def nsim_bands(self, r, d):
        """Per-band mean NSIM of patches r, d (N, 32, PATCH) -> (N, 32)."""
        def conv(m):
            return F.conv2d(F.pad(m[:, None], (1, 1, 1, 1), mode="replicate"), self.gauss)[:, 0]
        mr, md = conv(r), conv(d)
        vr, vd, vrd = conv(r * r) - mr * mr, conv(d * d) - md * md, conv(r * d) - mr * md
        intensity = (2 * mr * md + C1) / (mr * mr + md * md + C1)
        structure = (vrd + C3) / (torch.sqrt((vr * vd).clamp_min(1e-12)) + C3)
        return (intensity * structure).mean(dim=-1)

    def forward(self, deg, ref):
        with torch.autocast(device_type=deg.device.type, enabled=False):
            deg, ref = deg.float(), ref.float()
            n = min(deg.shape[-1], ref.shape[-1])
            deg, ref = _resample(deg[..., :n], self.sr), _resample(ref[..., :n], self.sr)
            rms = lambda s: torch.sqrt(torch.mean(s * s, dim=-1, keepdim=True).clamp_min(1e-20))  # noqa: E731
            deg = deg * rms(ref) / rms(deg)
            R, D = 10 * torch.log10(self.spectrogram(ref)), 10 * torch.log10(self.spectrogram(deg))
            R, D = R.clamp_min(-45.0), D.clamp_min(-45.0)
            floor = (torch.maximum(R.amax(dim=1), D.amax(dim=1)) - 45.0)[:, None]  # per frame
            R, D = torch.maximum(R, floor), torch.maximum(D, floor)
            low = torch.minimum(R.amin(dim=(1, 2)), D.amin(dim=(1, 2)))[:, None, None]
            R, D = R - low, D - low
            frames = R.shape[-1]
            first = PATCH // 2
            last = frames - PATCH if first < frames - PATCH else first + 1
            starts = [i - 1 for i in range(first, last, PATCH)]
            if not starts:
                raise ValueError(f"too short for ViSQOL: {frames} frames, {PATCH + first} needed")
            rp = torch.stack([R[..., s:s + PATCH] for s in starts], dim=1)  # (B, P, 32, PATCH)
            dp = torch.stack([D[..., s:s + PATCH] for s in starts], dim=1)
            B, P = rp.shape[:2]
            fv = self.nsim_bands(rp.reshape(B * P, NUM_BANDS, PATCH), dp.reshape(B * P, NUM_BANDS, PATCH))
            fvnsim = fv.reshape(B, P, NUM_BANDS).mean(dim=1)  # (B, 32)
            k = torch.exp(-self.gamma * torch.cdist(fvnsim, self.sv) ** 2)  # (B, n_sv)
            raw = k @ self.coef - self.rho
            return raw, raw.clamp(1.0, 5.0)
