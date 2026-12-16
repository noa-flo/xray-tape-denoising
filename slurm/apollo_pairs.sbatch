#!/bin/bash
#SBATCH --job-name=apollo_pairs
#SBATCH --account=cs-433   # the course account on Kuma (SCITAS): change it
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#
# Pairs to fine-tune Apollo (xdenoise/apollo_pairs.py): 6000 train clips and the 300 validation clips of the pairs of ft2,
# with ft1 and ft2's outputs (weights/ft1.pt, weights/ft2.pt) and h * x as inputs, x as target.
#     sbatch slurm/apollo_pairs.sbatch
# Settings (--export=ALL,NAME=value): INPUTS (default "ft1 ft2 hx"; two jobs can share the work, e.g. INPUTS=ft1 and
# INPUTS="ft2 hx"), MAX_TRAIN (default 6000; 0: all the train clips), OUT (default
# /scratch/$USER/xray_denoise/apollo_pairs), REUSE (another OUT: its files of the same clips are linked, not made again).
# Out of time: submit it again, it continues.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH=$PWD:${PYTHONPATH:-}

ROOT=${SCRATCH:-/scratch/$USER}/xray_denoise
python -m xdenoise.apollo_pairs --pairs "$ROOT/pairs_x" --pairs-hx "$ROOT/pairs" --out "${OUT:-$ROOT/apollo_pairs}" \
    --inputs ${INPUTS:-ft1 ft2 hx} --max-train "${MAX_TRAIN:-6000}" ${REUSE:+--reuse "$REUSE"}
