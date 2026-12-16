#!/bin/bash
#SBATCH --job-name=apollo_train
#SBATCH --account=cs-433   # the course account on Kuma (SCITAS): change it
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#
# Fine-tuning of Apollo from its released weights (xdenoise/apollo.py fit, xdenoise/paired_apollo.py) on the pairs of
# slurm/apollo_pairs.sbatch, with the input INPUT (ft1, ft2 or hx) and the target x.
#     sbatch --export=ALL,INPUT=ft2 slurm/train_apollo.sbatch
#     sbatch --time=00:30:00 --export=ALL,INPUT=ft2,QUICK=1 slurm/train_apollo.sbatch    quick test (2 tiny epochs)
# Settings: INPUT (required), BATCH (default 8 segments of 3 s; 4 if the GPU runs out of memory), QUICK=1,
# RUN (name of the run, default apollo_<INPUT>), PAIRS (default /scratch/$USER/xray_denoise/apollo_pairs),
# ARGS (more options of xdenoise/apollo.py fit, e.g. "--select lsd_fc --ema 0.999 --patience 20 --val-audio-every 2"),
# INIT (a best_model.pth to start from instead of the released weights, e.g. ~/xray_checkpoints/apollo_hx/best_model.pth).
# Results in ~/xray_checkpoints/<RUN> (apollo_quick_<INPUT>_<job> with QUICK, always a new one): fit.log, lightning_logs/ (curves),
# last.ckpt, best-*.ckpt, best_model.pth. Out of time: submit the same command again, it continues from last.ckpt.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

INPUT=${INPUT:?set INPUT=ft1, ft2 or hx: sbatch --export=ALL,INPUT=ft2 slurm/train_apollo.sbatch}
PAIRS=${PAIRS:-${SCRATCH:-/scratch/$USER}/xray_denoise/apollo_pairs}
if [ "${QUICK:-0}" = 1 ]; then OUT=$HOME/xray_checkpoints/apollo_quick_${INPUT}_$SLURM_JOB_ID; EXTRA=--quick; else OUT=$HOME/xray_checkpoints/${RUN:-apollo_$INPUT}; EXTRA=; fi

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) of Apollo's environment does not see the GPU: run python -m xdenoise.apollo setup")
print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
PY
python -m xdenoise.apollo fit --input "$INPUT" --pairs "$PAIRS" --out "$OUT" --batch "${BATCH:-8}" ${INIT:+--init "$INIT"} $EXTRA ${ARGS:-}
tail -3 "$OUT/fit.log"
