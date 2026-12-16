"""Makes the slim weights of ft1 and ft2 from the checkpoints of ZFTurbo's train.py (which also hold the optimizer, 2.7 GB).

    python scripts/export_weights.py ft1=<run>/model_mel_band_roformer_ep_49_si_sdr_7.1977.ckpt ft2=<run>/model_..._ckpt

Writes weights/ft1.pt, weights/ft2.pt (a plain state dict, ~900 MB) and fills weights/manifest.json with their size and
SHA-256. Upload weights/ft1.pt and weights/ft2.pt to the Hugging Face repo named in the manifest (at its root), commit the manifest.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xdenoise.download_weights import MANIFEST, sha256  # noqa: E402
from xdenoise.melband import _state  # noqa: E402


def main(args):
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": {}}
    for arg in args:
        name, ckpt = arg.split("=", 1)
        out = ROOT / "weights" / f"{name}.pt"
        torch.save(_state(ckpt), out)
        info = manifest["files"].setdefault(f"{name}.pt", {})
        info.update(size_mb=round(out.stat().st_size / 1e6), sha256=sha256(out), source_checkpoint=Path(ckpt).name)
        print(f"{out}: {info['size_mb']} MB")
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
