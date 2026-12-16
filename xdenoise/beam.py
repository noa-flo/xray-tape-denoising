"""The X-ray beam as a filter, from the model of the report (Section II-B): h is a skewed Gaussian along the tape.

This is the public formula only. The Tape Emulation Pipeline (TEP) that made our (clean, noisy) pairs is not part of
this repository (confidential); here the beam is rebuilt from its documented parameters, to know the cutoff `fc` of a
clip (needed by the grades, see metrics.py) and to draw its attenuation.

Parameters of the experiment (see the README):
    beam width 20 um (18-30 um in our random settings), angle 50 deg (40-60), tape speed 0.381 m/s, skew -0.5.
The beam covers `width / cos(angle)` of tape; the tape speed turns that length into a time.
"""
import numpy as np

TAPE_SPEED = 0.381  # m/s


def skewed_gauss(x, x0, fwhm, skew=0.0):
    """Gaussian with a different standard deviation on each side of x0 (area 1).

    sigma_left = fwhm (1 - skew) / 2.35 for x < x0, sigma_right = fwhm (1 + skew) / 2.35 otherwise; skew in [-1, 1].
    """
    skew = np.clip(skew, -1, 1)
    left, right = fwhm * (1 - skew) / 2.35, fwhm * (1 + skew) / 2.35
    y = np.where(x < x0, np.exp(-0.5 * ((x - x0) / left) ** 2), np.exp(-0.5 * ((x - x0) / right) ** 2))
    return y / np.sum(y)


def beam_response(size_um=20.0, angle_deg=50.0, skew=-0.5, speed=TAPE_SPEED, n_fft=2 ** 20):
    """(f, H): frequency (Hz) and complex response of the beam, between 0 and 1/(2 dx) with dx = 0.1 um of tape.

    The kernel is sampled over +-2.5 beam widths along the tape (um) and its Fourier transform is read in cycles per
    metre, then in Hz with the tape speed.
    """
    fwhm = size_um / np.cos(np.deg2rad(angle_deg))
    x = np.linspace(-2.5 * size_um, 2.5 * size_um, 4001)  # um along the tape
    h = skewed_gauss(x, 0.0, fwhm, skew)
    H = np.fft.rfft(h, n_fft)
    f = np.fft.rfftfreq(n_fft, d=(x[1] - x[0]) * 1e-6) * speed  # cycles per m -> Hz
    return f, H


def beam_cutoff_hz(size_um=20.0, angle_deg=50.0, skew=-0.5, speed=TAPE_SPEED, drop_db=3.0):
    """Frequency (Hz) where the beam attenuates the sound by `drop_db` (the cutoff fc of the report, -3 dB)."""
    f, H = beam_response(size_um, angle_deg, skew, speed)
    H = np.abs(H)
    return float(f[np.argmax(H < H[0] * 10 ** (-drop_db / 20))])


def attenuation_db(freqs, **kwargs):
    """Attenuation of the beam (dB, <= 0) at `freqs` (Hz)."""
    f, H = beam_response(**kwargs)
    H = np.abs(H)
    return 20 * np.log10(np.interp(freqs, f, H) / H[0])


if __name__ == "__main__":
    print(f"fc (-3 dB) = {beam_cutoff_hz():.0f} Hz; attenuation at 20 kHz = {attenuation_db([20000.0])[0]:.1f} dB")
