"""Keeping some noise: the readout put back around fc on top of a denoiser's output (numpy and librosa only, nothing trained).

    y = den + alpha(f) * (noisy - den)        in an STFT of 2048 points (hop 512)

Feedback of the PSI and the MJF on real readouts: the denoiser's output is smooth, "like an over-compressed MP3"; they
would rather keep a little more noise and a more natural sound. Well below fc the denoiser does well: its output is
kept. Near fc and above, it removes nearly everything although the readout still holds music under the noise; higher
up the beam has taken the music away and the readout is only noise. So the readout is put back in a band around fc:

- rise: alpha goes from 0 at RISE * fc up to alpha0 at fc (raised cosine on a log-frequency axis);
- fall: above fc, alpha0 * |H(f)| / |H(fc)| (|H|: the beam of beam.py, the music-to-noise ratio of the readout falls like it);
- stop: faded out over the half octave before `stop * fc`, beyond which nothing of the music is left (there it would
  only add noise).

    python -m xdenoise.blend noisy.wav denoised.wav out.wav --alpha 0.3 --stop 2     # fc from --fc, or from the beam settings
"""
import argparse

import librosa
import numpy as np
import soundfile as sf

from . import SR

N_FFT, HOP = 2048, 512
RISE = 0.5
SKEW = -0.5  # the nominal beam (beam.py)


def _beam_table(skew=SKEW):
    """|H| of the skewed Gaussian beam as a function of f / fc, fc being its -3 dB point."""
    x = np.linspace(-8, 8, 16001)  # in widths (FWHM 1)
    sl, sr = (1 - skew) / 2.35, (1 + skew) / 2.35
    h = np.where(x < 0, np.exp(-0.5 * (x / sl) ** 2), np.exp(-0.5 * (x / sr) ** 2))
    H = np.abs(np.fft.rfft(h / h.sum(), 2 ** 19))
    f = np.fft.rfftfreq(2 ** 19, d=x[1] - x[0])
    return f / f[np.argmax(H < 10 ** (-3 / 20))], H


BEAM_R, BEAM_H = _beam_table()
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)


def to_level(den, noisy):
    """`den` scaled to the level of the music in `noisy` (projection of noisy on den: the noise is not correlated with it)."""
    return den * (noisy @ den) / max(den @ den, 1e-30)


def alpha_curve(f, fc, alpha, stop):
    """The weight of the readout at each frequency f (Hz) for a beam of cutoff fc."""
    r = np.maximum(np.asarray(f, dtype=float) / fc, 1e-6)
    rise = np.sin(0.5 * np.pi * np.clip(np.log(r / RISE) / np.log(1 / RISE), 0, 1)) ** 2
    fall = np.minimum(1.0, np.interp(r, BEAM_R, BEAM_H, right=BEAM_H[-1]) / 10 ** (-3 / 20))
    fade = np.cos(0.5 * np.pi * np.clip(np.log(r / (stop / np.sqrt(2))) / np.log(np.sqrt(2)), 0, 1)) ** 2
    return alpha * rise * fall * fade


def blend(noisy, den, fc, alpha=0.3, stop=2.0):
    """`den` (already at the level of `noisy`: to_level) plus the weighted readout, same length as `noisy`."""
    S = lambda s: librosa.stft(s, n_fft=N_FFT, hop_length=HOP)  # noqa: E731
    N, D = S(noisy), S(den)
    return librosa.istft(D + alpha_curve(FREQS, fc, alpha, stop)[:, None] * (N - D), hop_length=HOP, length=len(noisy))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("noisy"), p.add_argument("denoised"), p.add_argument("out")
    p.add_argument("--fc", type=float, help="cutoff of the beam (Hz); default: that of the nominal beam of beam.py")
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--stop", type=float, default=2.0, help="fade out before stop x fc")
    a = p.parse_args()
    from . import beam

    fc = a.fc or beam.beam_cutoff_hz()
    noisy, den = (sf.read(f, dtype="float64")[0] for f in (a.noisy, a.denoised))
    n = min(len(noisy), len(den))
    y = blend(noisy[:n], to_level(den[:n], noisy[:n]), fc, a.alpha, a.stop)
    sf.write(a.out, y / max(np.abs(y).max(), 1e-9) * 0.9, SR)
    print(f"{a.out}: readout put back around fc = {fc:.0f} Hz (alpha {a.alpha}, to {a.stop} fc)")


if __name__ == "__main__":
    main()
