"""Grades of a restored clip against the clean clip x (Section II-D and Tables I and II of the report).

Every grade is made on the clip as the models give it (mono, 44.1 kHz) and does not depend on its level:

- SI-SDR (dB, higher is better): `si_sdr(x, y)` on the whole band, and per band relative to the cutoff `fc` of the beam
  (-3 dB, see beam.py): `< fc`, `fc-2fc`, `2fc-4fc`, `> 4fc`. Below fc the beam lets the sound through (denoising,
  graded sample by sample); above it the beam and the noise have taken it, the model has to make it up.
- treble balance (dB, 0 is best): energy above fc relative to below, for y minus the same for x. `treble_2fc`: the same
  above 2 fc.
- LSD, log-spectral distance (dB, lower is better), on the whole band and above fc. Treble that is made up cannot have
  the phase of x, so the LSD compares magnitudes only.
- coherence with x and level against x per frequency (on f / fc), to see where x is still in the output.

`x` is the clean clip as the simulator reads it (aligned with the noisy clip, see the README, "Data format").
"""
import numpy as np
from scipy.signal import butter, coherence, sosfiltfilt, welch

BANDS = {"low": (0, 1), "b1": (1, 2), "b2": (2, 4), "b3": (4, None)}  # in units of fc
GRADES = ["si_sdr", *[f"si_sdr_{b}" for b in BANDS], "treble", "treble_2fc", "lsd", "lsd_fc"]
FREQ = np.linspace(0, 6, 121)  # f / fc grid of the coherence and level curves
NPERSEG = 2048


def si_sdr(clean, y):
    """Scale-invariant SDR (dB) of y against clean, after the best scaling of clean (both without their mean)."""
    clean, y = clean - clean.mean(), y - y.mean()
    energy = clean @ clean
    if energy == 0:
        return float("nan")
    a = (y @ clean) / energy
    residual = y - a * clean
    return float(10 * np.log10((a * a * energy) / max(residual @ residual, 1e-30)))


def lowpass(y, sr, fc, order=8):
    """Butterworth low-pass at fc, forward and backward: no phase shift (the SI-SDR compares samples)."""
    return sosfiltfilt(butter(order, fc, fs=sr, output="sos"), y)


def band(y, sr, lo, hi):
    """y between lo and hi Hz (hi None: high-pass; lo 0: low-pass), 8th order Butterworth, zero phase."""
    if lo and hi and hi < sr / 2 * 0.99:
        sos = butter(8, [lo, hi], btype="band", fs=sr, output="sos")
    elif lo:
        sos = butter(8, lo, btype="high", fs=sr, output="sos")
    else:
        sos = butter(8, hi, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def high_balance_db(clean, y, sr, fc):
    """Energy above fc relative to below fc, for y minus for the clean clip (dB). Does not depend on the level.

    0: as much treble as the clean clip; > 0: more (noise left); < 0: less (treble removed with the noise).
    """
    def ratio(s):
        low = lowpass(s, sr, fc)
        return 10 * np.log10(np.sum((s - low) ** 2) / max(np.sum(low ** 2), 1e-20))

    return ratio(y) - ratio(clean)


def lsd(ref, y, sr, lo=0.0):
    """LSD (dB) of y against ref at the level of y, above lo Hz (floor: 80 dB under the loudest bin of ref)."""
    import librosa
    a = (y @ ref) / max(ref @ ref, 1e-30)
    R, Y = (10 * np.log10(np.abs(librosa.stft(s, n_fft=2048, hop_length=512)) ** 2 + 1e-20) for s in (a * ref, y))
    floor = R.max() - 80
    e = np.mean((np.maximum(R, floor) - np.maximum(Y, floor)) ** 2, axis=1)
    return float(np.sqrt(np.mean(e[librosa.fft_frequencies(sr=sr, n_fft=2048) >= lo])))


def grade_clip(x, outputs, sr, fc, spectra=True):
    """Grades of several outputs of one clip against x.

    outputs: {method: waveform}. Returns (rows, coh, level): rows = [{"method", *GRADES}], and (if `spectra`) the
    coherence with x and the level against x of each method on the FREQ grid (f / fc).
    """
    x = np.asarray(x, dtype=np.float64)
    ref_bands = {b: band(x, sr, lo * fc, hi * fc if hi else None) for b, (lo, hi) in BANDS.items()}
    if spectra:
        _, pxx = welch(x, fs=sr, nperseg=NPERSEG)
    rows, coh, level = [], {}, {}
    for m, y in outputs.items():
        y = np.asarray(y, dtype=np.float64)[:len(x)]
        y = np.pad(y, (0, len(x) - len(y)))
        g = {"si_sdr": si_sdr(x, y)}
        for b, (lo, hi) in BANDS.items():
            g[f"si_sdr_{b}"] = si_sdr(ref_bands[b], band(y, sr, lo * fc, hi * fc if hi else None))
        g["treble"], g["treble_2fc"] = high_balance_db(x, y, sr, fc), high_balance_db(x, y, sr, 2 * fc)
        g["lsd"], g["lsd_fc"] = lsd(x, y, sr), lsd(x, y, sr, fc)
        rows.append({"method": m, **g})
        if spectra:
            f, c = coherence(x, y, fs=sr, nperseg=NPERSEG)
            _, pyy = welch(y, fs=sr, nperseg=NPERSEG)
            a = (y @ x) / max(x @ x, 1e-30)  # gain of y against x (as in the SI-SDR)
            ratio = 10 * np.log10(np.maximum(pyy, 1e-30) / np.maximum(a * a * pxx, 1e-30))
            coh[m] = np.interp(FREQ, f / fc, c).astype(np.float32)
            level[m] = np.interp(FREQ, f / fc, ratio).astype(np.float32)
    return rows, coh, level
