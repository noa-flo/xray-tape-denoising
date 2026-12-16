#!/bin/bash
#SBATCH --job-name=ft_pairs
#SBATCH --account=cs-433   # the course account on Kuma (SCITAS): change it
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1               # not used, but every partition of Kuma is a GPU partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#
# (noisy, target) pairs of the music clips of $SOURCE (made by TEP, see the README, "Data format"), in /scratch/$USER/xray_denoise/pairs.
#     sbatch slurm/pairs.sbatch
# Stopped or out of time: submit it again, it continues. Other settings: PAIRS=<folder> and ARGS="<options of
# xdenoise.pairs pairs>", e.g. sbatch --export=ALL,ARGS="--configs random_readout readout_only" slurm/pairs.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH=$PWD:${PYTHONPATH:-}

PAIRS=${PAIRS:-${SCRATCH:-/scratch/$USER}/xray_denoise/pairs}
python -m xdenoise.pairs pairs --source "${SOURCE:?set SOURCE=<folder with index.jsonl made by TEP>}" --out "$PAIRS" ${ARGS:-}
