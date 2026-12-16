"""Downloads our fine-tuned weights from our public Hugging Face repo of weights (too big for git): `weights/manifest.json` lists them.

    python -m xdenoise.download_weights            # weights/ft1.pt, weights/ft2.pt, weights/apollo_hx/best_model.pth
    python -m xdenoise.download_weights --all      # also the other models of the report (Apollo ft1, ft2, perceptual variants, ...)
    python -m xdenoise.download_weights apollo_hx/best_model.pth      # only the files named

aufr33's denoiser and Apollo's released weights (the starting points of our fine-tunings) come from their authors and
are downloaded on first use (melband.fetch, apollo.released_weights).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "weights" / "manifest.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    import argparse
    from huggingface_hub import hf_hub_download
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="also the models marked optional in the manifest")
    ap.add_argument("files", nargs="*", help="only these files of the manifest (default: the three of the final pipeline)")
    args = ap.parse_args(argv)
    m = json.loads(MANIFEST.read_text())
    for name, info in m["files"].items():
        if args.files and name not in args.files:
            continue
        if not args.files and info.get("optional") and not args.all:
            continue
        path = ROOT / "weights" / name
        if path.exists() and (not info.get("sha256") or sha256(path) == info["sha256"]):
            print(f"{name}: already there")
            continue
        print(f"downloading {name} from {m['repo']}", flush=True)
        got = hf_hub_download(m["repo"], name, repo_type=m["repo_type"], local_dir=ROOT / "weights")
        if info.get("sha256") and sha256(got) != info["sha256"]:
            raise SystemExit(f"{name}: wrong checksum")
    print("weights ready")


if __name__ == "__main__":
    main()
