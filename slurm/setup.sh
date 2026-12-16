#!/bin/bash
# Prepares a cluster node for the fine-tuning of Mel-Band RoFormer and Apollo. Run it once, on the login node (internet),
# from the repository:
#     bash slurm/setup.sh
# Can be run again at any time. It makes .venv, clones ZFTurbo's training code (external/) and Apollo's (third_party/),
# downloads aufr33's weights and the weights released by Apollo's authors.
set -euo pipefail
cd "$(dirname "$0")/.."

MSS=external/Music-Source-Separation-Training
COMMIT=a939b38dcf606c6e444aadacd133ef741e4df507   # the commit of ZFTurbo's code used by xdenoise/melband.py

echo "== Environment (uv, requirements-train.txt)"
command -v uv >/dev/null || python3 -m pip install --user -q uv
[ -d .venv ] || uv venv -q --python 3.12
source .venv/bin/activate
# On Kuma (SCITAS) the driver runs CUDA 12.6 at most: torch from the CUDA 12.6 index. Elsewhere: TORCH_BACKEND=auto.
uv pip install -q torch torchaudio --torch-backend "${TORCH_BACKEND:-cu126}"
uv pip install -q -r requirements-train.txt
python -c "import torch; print(f'torch {torch.__version__}, CUDA {torch.version.cuda}')"

echo "== ZFTurbo's training code in $MSS"
if [ ! -d "$MSS/.git" ]; then
    git clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git "$MSS"
fi
git -C "$MSS" fetch -q origin
git -C "$MSS" checkout -q "$COMMIT"

echo "== aufr33's weights, Apollo's code and released weights"
PYTHONPATH=$PWD python -c "from xdenoise.melband import fetch; print(*fetch(), sep='\n')"
PYTHONPATH=$PWD python -m xdenoise.apollo setup

mkdir -p logs
echo
echo "Ready. Next: sbatch slurm/pairs.sbatch (see README.md)"

echo "== Optional, for the variants of step 2 that did not make the final model (A2SB: 4.6 GB; BS-RoFormer SW: 700 MB)"
if [ "${WITH_VARIANTS:-0}" = 1 ]; then
    PYTHONPATH=$PWD python -m xdenoise.a2sb setup
    PYTHONPATH=$PWD python -m xdenoise.stems
else
    echo "skipped: WITH_VARIANTS=1 bash slurm/setup.sh to download them"
fi
