#!/bin/bash
#SBATCH --job-name=a2sb_train
#SBATCH --account=cs-433   # the course account on Kuma (SCITAS): change it
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#
# Fine-tuning of one of the two networks of A2SB (SPLIT: 0.0_0.5 or 0.5_1.0, the two halves of the diffusion) on the
# pairs ft2's output -> x (xdenoise/a2sb_train.py, xdenoise/a2sb.py fit). Needs `python -m xdenoise.a2sb setup` (login node) and
# the pairs of slurm/apollo_pairs.sbatch with ft2 (INPUTS="ft2 hx").
#     sbatch --export=ALL,SPLIT=0.0_0.5 slurm/train_a2sb.sbatch
#     sbatch --time=00:45:00 --export=ALL,SPLIT=0.0_0.5,QUICK=1 slurm/train_a2sb.sbatch     quick test (20 updates)
# Settings: SPLIT (required), BATCH (default 2 segments of 3 s, 8 accumulated; 1 if the GPU runs out of memory),
# STEPS (updates, default 3000), QUICK=1.
# The run (Lightning checkpoints, ~7 GB each) is on the scratch: /scratch/$USER/xray_denoise/a2sb_runs/<SPLIT>; the best network goes
# to ~/xray_checkpoints/a2sb_ft2/A2SB_twosplit_<SPLIT>_ft2.ckpt (2.3 GB), the curves next to it.
# Out of time: submit the same command again, it continues from last.ckpt.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SPLIT=${SPLIT:?set SPLIT=0.0_0.5 or 0.5_1.0: sbatch --export=ALL,SPLIT=0.0_0.5 slurm/train_a2sb.sbatch}
ROOT=${SCRATCH:-/scratch/$USER}/xray_denoise
if [ "${QUICK:-0}" = 1 ]; then
    RUN=$ROOT/a2sb_runs/quick_$SPLIT; KEEP=$HOME/xray_checkpoints/a2sb_quick; EXTRA=--quick
else
    RUN=$ROOT/a2sb_runs/$SPLIT; KEEP=$HOME/xray_checkpoints/a2sb_ft2; EXTRA=
fi
MANIFESTS=$ROOT/a2sb_pairs_$SPLIT   # one per job: the two jobs can start at the same time

third_party/diffusion-audio-restoration/.venv/bin/python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) of A2SB's environment does not see the GPU: run python -m xdenoise.a2sb setup")
print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
PY
python -m xdenoise.a2sb manifest --apollo-pairs "$ROOT/apollo_pairs" --pairs "$ROOT/pairs_x" --out "$MANIFESTS"
python -m xdenoise.a2sb fit --split "$SPLIT" --manifests "$MANIFESTS" --run "$RUN" \
    --export "$KEEP/A2SB_twosplit_${SPLIT}_ft2.ckpt" --batch "${BATCH:-2}" --max-steps "${STEPS:-3000}" $EXTRA
mkdir -p "$KEEP/$SPLIT"
cp -r "$RUN/lightning_logs" "$RUN/pre_valid.json" "$RUN/fit.log" "$RUN/fit.json" "$KEEP/$SPLIT/"   # the curves
tail -3 "$RUN/fit.log"
