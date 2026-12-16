#!/bin/bash
#SBATCH --job-name=ft_train
#SBATCH --account=cs-433   # the course account on Kuma (SCITAS): change it
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G                 # l40s: at most 5.9 GB per CPU (8 x 5.9 = 47 GB)
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out
#
# Fine-tuning of Mel-Band RoFormer (aufr33 denoise) with ZFTurbo's train.py, on the pairs of slurm/pairs.sbatch.
#     sbatch --time=00:45:00 --export=ALL,QUICK=1 slurm/train_melband.sbatch      quick test: 1 epoch of 20 steps (run "quick")
#     sbatch slurm/train_melband.sbatch                                           run "ft1": 50 epochs of 1000 steps
# Settings (--export=ALL,NAME=value,...): RUN (name of the run), EPOCHS, STEPS, BATCH (default: from the GPU memory).
# Out of time: submit the same command again, the run continues from its last checkpoint.
# Results: /scratch/$USER/xray_denoise/runs/<RUN>; best and last checkpoints copied to ~/xray_checkpoints/<RUN>.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
REPO=$PWD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory lost to fragmentation
export PYTHONPATH=$PWD:${PYTHONPATH:-}                    # xdenoise/ (the job later moves to the folder of train.py)

QUICK=${QUICK:-0}
if [ "$QUICK" = 1 ]; then RUN=${RUN:-quick}; EPOCHS=1; STEPS=20; else RUN=${RUN:-ft1}; fi
EPOCHS=${EPOCHS:-50}
STEPS=${STEPS:-1000}
ROOT=${SCRATCH:-/scratch/$USER}/xray_denoise
PAIRS=${PAIRS:-$ROOT/pairs}
RESULTS=$ROOT/runs/$RUN
KEEP=$HOME/xray_checkpoints/$RUN
MODELS=$REPO/weights/aufr33
MSS=$REPO/external/Music-Source-Separation-Training

python - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) does not see the GPU: run slurm/setup.sh")
print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
EOF
[ -f "$PAIRS/pairs.jsonl" ] || { echo "No pairs in $PAIRS: run xdenoise.pairs (see README) first"; exit 1; }
[ -d "$MSS" ] || { echo "No $MSS: run slurm/setup.sh first"; exit 1; }
python -c "from xdenoise.melband import fetch; fetch()"   # downloaded again if the scratch was cleaned

mkdir -p "$RESULTS"
python -m xdenoise.pairs config --base "$MODELS/model_mel_band_roformer_denoise.yaml" --out "$RESULTS/config.yaml" \
    --epochs "$EPOCHS" --steps "$STEPS" ${BATCH:+--batch $BATCH}

if [ -f "$RESULTS/last_mel_band_roformer.ckpt" ]; then
    echo "Run $RUN: continuing from its last checkpoint"
    START=(--start_check_point "$RESULTS/last_mel_band_roformer.ckpt"
           --load_optimizer --load_scheduler --load_epoch --load_best_metric)
else
    echo "Run $RUN: starting from aufr33 (its score on the validation comes first: the number to beat)"
    START=(--start_check_point "$MODELS/denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt" --pre_valid)
fi

# every 20 min: best checkpoint copied to $KEEP, the older ones deleted (2.7 GB each)
( while sleep 1200; do python -m xdenoise.pairs keep --results "$RESULTS" --dest "$KEEP" || true; done ) &
KEEPER=$!
trap 'kill $KEEPER 2>/dev/null || true' EXIT

cd "$MSS"
python train.py --model_type mel_band_roformer --config_path "$RESULTS/config.yaml" "${START[@]}" \
    --data_path "$PAIRS/train" --dataset_type 4 --valid_path "$PAIRS/valid" --results_path "$RESULTS" \
    --metrics si_sdr sdr --metric_for_scheduler si_sdr \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" --pin_memory --device_ids 0 2>&1 | tee -a "$RESULTS/train.log"

python -m xdenoise.pairs keep --results "$RESULTS" --dest "$KEEP" --last
cp "$RESULTS/config.yaml" "$KEEP/"   # its chunk size, for xdenoise.evaluate
echo "Done. Checkpoints: $KEEP"
