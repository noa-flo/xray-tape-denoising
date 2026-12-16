"""Mel-Band RoFormer (Wang et al., 2023), step 1 of the pipeline: download, load, denoise a clip.

The network is the implementation of ZFTurbo's Music-Source-Separation-Training (MSST) at a fixed commit. Its code and
the weights of the denoiser of aufr33 (our starting point) are downloaded once to `third_party/` and `weights/aufr33/`.
Our fine-tuned weights (`ft1`: target h * x, `ft2`: target x, see the report) are plain state dicts, `weights/ft1.pt`
and `weights/ft2.pt`: `python -m xdenoise.download_weights` (Hugging Face).
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import SR

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "third_party" / "mss"
WEIGHTS = ROOT / "weights"
REPO = "https://github.com/ZFTurbo/Music-Source-Separation-Training"
COMMIT = "a939b38dcf606c6e444aadacd133ef741e4df507"
CODE_FILES = ["models/bs_roformer/mel_band_roformer.py", "models/bs_roformer/attend.py"]
RELEASE = f"{REPO}/releases/download/v.1.0.7"
CONFIG = "model_mel_band_roformer_denoise.yaml"  # one config for aufr33's checkpoints and ours
AUFR33 = "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
CHUNK = {"aufr33": 352800, "ft1": 176400, "ft2": 176400}  # samples the model sees at once (8 s for aufr33, 4 s for ours)
CLIP_CHUNK = 352800  # 8 s: the chunks to restore a clip. With the 4 s ft1 and ft2 were trained on, they leave a little noise at the ends of a clip


def _download(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {path.name}", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    return path


def fetch(weights=True):
    """Code, config and (if `weights`) aufr33's weights, downloaded if missing. Returns (config path, aufr33 weights path or None)."""
    for f in CODE_FILES:
        _download(f"{REPO.replace('github.com', 'raw.githubusercontent.com')}/{COMMIT}/{f}", CODE / f)
    for d in ("models", "models/bs_roformer"):
        (CODE / d / "__init__.py").touch()
    return (_download(f"{RELEASE}/{CONFIG}", WEIGHTS / "aufr33" / CONFIG),
            _download(f"{RELEASE}/{AUFR33}", WEIGHTS / "aufr33" / AUFR33) if weights else None)


def _state(path):
    """The weights of a checkpoint: aufr33's, a checkpoint of train.py (with its optimizer) or our slim state dict."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "state_dict", "state"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    return {k.replace("_orig_mod.", "").removeprefix("module."): v for k, v in state.items()}


def load(name="aufr33", device=None):
    """The model `name` ("aufr33", "ft1", "ft2", or a path to weights) in eval mode on `device`. Returns (model, chunk)."""
    config_path, aufr33 = fetch(weights=name == "aufr33")   # ft1 and ft2 do not need aufr33's checkpoint
    config = yaml.load(config_path.read_text(), Loader=yaml.FullLoader)  # FullLoader: the config holds a python tuple
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from models.bs_roformer.mel_band_roformer import MelBandRoformer

    weights = aufr33 if name == "aufr33" else (WEIGHTS / f"{name}.pt" if name in ("ft1", "ft2") else Path(name))
    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found: python -m xdenoise.download_weights")
    model = MelBandRoformer(**config["model"])
    model.load_state_dict(_state(weights))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(device).eval(), CHUNK.get(name, 176400)


@torch.no_grad()
def denoise(model, noisy, chunk_size, overlap=4, batch_size=2):
    """Denoised version of a mono clip (numpy, any length), at the length of the clip.

    The checkpoints are stereo: the clip goes on both channels, and the two output channels are averaged.
    Clips longer than `chunk_size` samples (the length the model was trained on) are cut in chunks that overlap
    (`overlap` chunks over each sample), denoised by batches and added back with a Hann window.
    The clip is extended at both ends by its mirror image (reflect), not by zeros: a jump from digital silence to
    full noise looks like the attack of a sound to the model, which then keeps noise at the start and the end.
    """
    device = next(model.parameters()).device
    n = len(noisy)
    x = torch.from_numpy(np.asarray(noisy, dtype=np.float32)).expand(2, n)
    amp = dict(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")

    def run(chunks):
        with torch.autocast(**amp):
            y = model(chunks.to(device)).float().cpu()
        return F.pad(y, (0, chunks.shape[-1] - y.shape[-1]))  # the ISTFT can give back a few samples less

    if n <= chunk_size:
        return run(x[None])[0].mean(0).numpy()

    step = chunk_size // overlap
    pad = chunk_size - step
    end = pad + n + (-(n + pad) % step) + pad  # every sample of the clip under `overlap` chunks
    x = F.pad(x[None], (pad, end - pad - n), mode="reflect")[0]  # mirror, not zeros (see above)
    starts = list(range(0, x.shape[-1] - chunk_size + 1, step))
    window = torch.hann_window(chunk_size)
    out, weight = torch.zeros_like(x), torch.zeros(x.shape[-1])
    for i in range(0, len(starts), batch_size):
        batch = starts[i:i + batch_size]
        for s, y in zip(batch, run(torch.stack([x[:, s:s + chunk_size] for s in batch]))):
            out[:, s:s + chunk_size] += y * window
            weight[s:s + chunk_size] += window
    return (out / weight.clamp_min(1e-8))[:, pad:pad + n].mean(0).numpy()
