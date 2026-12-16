"""The two-step pipeline of the report: noisy clip -> Mel-Band RoFormer (ft1) -> Apollo fine-tuned on h * x.

    python -m xdenoise.restore noisy.wav restored.wav [--denoiser ft1] [--apollo hx]

Step 1 removes the noise below the cutoff of the beam (the target of ft1 is h * x, the music read by the beam, without
noise); step 2 (Apollo) makes up the treble that the beam attenuated. Both work on mono 44.1 kHz audio, at any length.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from . import SR, apollo, melband


def read_mono(path):
    y, sr = sf.read(path, dtype="float64", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, the models work at {SR} Hz")
    return y.mean(axis=1)


class Restorer:
    """Both steps, loaded once. `denoiser`: "aufr33" (as released), "ft1" or "ft2"; `apollo_ckpt`: path or None (step 1 only)."""

    def __init__(self, denoiser="ft1", apollo_ckpt=apollo.HX, device=None):
        self.denoiser, _ = melband.load(denoiser, device)
        self.chunk = melband.CLIP_CHUNK  # 8 s, not the 4 s of training: no noise left at the ends of the clip
        self.apollo = apollo.load(apollo_ckpt, device) if apollo_ckpt else None

    def denoise(self, noisy):
        """Step 1 only: what the denoiser gives back."""
        return melband.denoise(self.denoiser, noisy, self.chunk, overlap=4, batch_size=4).astype(np.float64)

    def __call__(self, noisy):
        """(denoised, restored): the outputs of step 1 and of step 2."""
        denoised = self.denoise(noisy)
        return denoised, (apollo.restore(self.apollo, denoised) if self.apollo else denoised)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--denoiser", default="ft1", help="aufr33, ft1, ft2 or a path to weights")
    p.add_argument("--apollo", default=str(apollo.HX), help="checkpoint of Apollo, or 'none' for step 1 only")
    args = p.parse_args()
    r = Restorer(args.denoiser, None if args.apollo == "none" else args.apollo)
    _, y = r(read_mono(args.input))
    sf.write(args.output, 0.9 * y / max(np.abs(y).max(), 1e-9), SR, subtype="PCM_16")
    print(f"wrote {args.output}")
