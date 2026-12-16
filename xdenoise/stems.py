"""BS-RoFormer SW (jarredou): music source separation into 6 stems (bass, drums, other, vocals, guitar, piano).

The network is the BS-RoFormer of ZFTurbo's Music-Source-Separation-Training (same fixed commit as xdenoise/melband.py);
the weights are those of BS-RoFormer SW (the 6-stem model of MVSEP's "BS Roformer SW"), from the Hugging Face mirror
enerjazzer/BS-ROFO-SW-Fixed (the original account is gone). The code goes to third_party/mss (as Mel-Band RoFormer's), the weights (700 MB) to weights/bs_roformer_sw/:
run `python -m xdenoise.stems` where there is internet (on Kuma: the login node).

A stem the music does not hold comes out (nearly) silent: the 6 stems are not a fixed band, they are where each part
goes when it is there. Anything that is not bass, drums, vocals, guitar or piano (strings, winds, synths...) goes to
"other": for classical music, nearly everything.
"""
import hashlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import SR, melband

ROOT = melband.WEIGHTS / "bs_roformer_sw"
CKPT = ROOT / "BS-Rofo-SW-Fixed.ckpt"
URL = "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt"
SHA256 = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"
CODE = ["models/bs_roformer/bs_roformer.py", "models/bs_roformer/attend.py"]
INSTRUMENTS = ["bass", "drums", "other", "vocals", "guitar", "piano"]  # the order of its outputs
MODEL = {"dim": 256, "depth": 12, "stereo": True, "num_stems": 6, "time_transformer_depth": 1, "freq_transformer_depth": 1,
         "dim_head": 64, "heads": 8, "attn_dropout": 0.1, "ff_dropout": 0.1, "flash_attn": True, "dim_freqs_in": 1025,
         "stft_n_fft": 2048, "stft_hop_length": 512, "stft_win_length": 2048, "stft_normalized": False,
         "mask_estimator_depth": 2, "multi_stft_resolution_loss_weight": 1.0,
         "multi_stft_resolutions_window_sizes": (4096, 2048, 1024, 512, 256), "multi_stft_hop_size": 147,
         "multi_stft_normalized": False}  # its config (BS-Rofo-SW-Fixed.yaml)
CHUNK = 588800  # its inference chunk (13.4 s at 44.1 kHz)


def fetch():
    """Code and weights, downloaded if missing (the weights checked against their sha256). Returns the weights' path."""
    for f in CODE:
        melband._download(f"{melband.REPO.replace('github.com', 'raw.githubusercontent.com')}/{melband.COMMIT}/{f}",
                          melband.CODE / f)
    for d in ("models", "models/bs_roformer"):
        (melband.CODE / d / "__init__.py").touch()
    if not CKPT.exists():
        melband._download(URL, CKPT)
        h = hashlib.sha256()
        with open(CKPT, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != SHA256:
            CKPT.rename(CKPT.with_suffix(".bad"))
            raise RuntimeError(f"{CKPT.name}: sha256 {h.hexdigest()}, expected {SHA256} (moved to .bad)")
    return CKPT


def load(device=None):
    """The model in eval mode on `device` (default: GPU if there is one)."""
    fetch()
    if str(melband.CODE) not in sys.path:
        sys.path.insert(0, str(melband.CODE))
    from models.bs_roformer.bs_roformer import BSRoformer

    model = BSRoformer(**MODEL)
    try:
        state = torch.load(CKPT, map_location="cpu", weights_only=True)
    except Exception:  # it holds more than tensors; the file is the one of SHA256 (checked by fetch)
        state = torch.load(CKPT, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state.get("state", state)) if isinstance(state, dict) else state
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{CKPT.name} does not fit the BS-RoFormer of {melband.COMMIT[:7]}: missing {missing[:5]}..., "
                           f"unexpected {unexpected[:5]}...")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(device).eval()


@torch.no_grad()
def separate(model, y, chunk=CHUNK, overlap=2, batch_size=2):
    """The 6 stems of a mono clip y (numpy), as an array (6, len(y)) in the order of INSTRUMENTS, at y's scale.

    As xdenoise.melband.denoise: y on both channels (the model is stereo), the two output channels averaged; chunks of
    `chunk` samples, `overlap` chunks over each sample, added back with a Hann window; the clip extended at both ends
    by its mirror image."""
    device = next(model.parameters()).device
    n = len(y)
    x = torch.from_numpy(np.asarray(y, dtype=np.float32)).expand(2, n)
    amp = dict(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")

    def run(chunks):  # (b, 2, chunk) -> (b, 6, 2, chunk)
        with torch.autocast(**amp):
            s = model(chunks.to(device)).float().cpu()
        return F.pad(s, (0, chunks.shape[-1] - s.shape[-1]))

    if n <= chunk:
        pad = chunk - n
        x = F.pad(x[None], (0, pad), mode="reflect" if pad < n else "constant")[0]
        return run(x[None])[0, :, :, :n].mean(1).numpy()
    step = chunk // overlap
    pad = chunk - step
    end = pad + n + (-(n + pad) % step) + pad
    x = F.pad(x[None], (pad, end - pad - n), mode="reflect")[0]
    starts = list(range(0, x.shape[-1] - chunk + 1, step))
    window = torch.hann_window(chunk)
    out, weight = torch.zeros(len(INSTRUMENTS), 2, x.shape[-1]), torch.zeros(x.shape[-1])
    for i in range(0, len(starts), batch_size):
        batch = starts[i:i + batch_size]
        for s, z in zip(batch, run(torch.stack([x[:, s:s + chunk] for s in batch]))):
            out[..., s:s + chunk] += z * window
            weight[s:s + chunk] += window
    return (out / weight.clamp_min(1e-8))[..., pad:pad + n].mean(1).numpy()


def restore_by_stem(y, separate_fn, restore_fn, active_db=-30.0):
    """Step 2 on each instrument alone: `y` (ft2's output) is separated (`separate_fn(y)`: (6, len(y)), see separate()), each
    stem louder than `active_db` (dB re. y) goes through `restore_fn` (Apollo, A2SB...: array -> array of the same length),
    the other stems and what the separation leaves (y minus the sum of the stems) are added back as they are.
    Returns the sum and the names of the active stems. Used by the variant 'ft2 -> stems -> Apollo / A2SB' of the report."""
    S = separate_fn(y)
    out = y - S.sum(0)  # what the separation leaves
    e = float((y ** 2).sum())
    active = []
    for name, z in zip(INSTRUMENTS, S):
        if 10 * np.log10(float((z ** 2).sum()) / e + 1e-20) > active_db:
            active.append(name)
            z = np.asarray(restore_fn(z))[:len(y)]
            z = np.pad(z, (0, len(y) - len(z)))
        out = out + z
    return out, active


if __name__ == "__main__":  # python -m xdenoise.stems: download (login node of Kuma)
    print(f"BS-RoFormer SW: {fetch()}")
