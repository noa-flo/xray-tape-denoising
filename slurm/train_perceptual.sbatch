#!/bin/bash
#SBATCH --job-name=ft2_paqm
#SBATCH --account=cs-433   # the course account on Kuma (SCITAS): change it
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
#
# ft2 fine-tuned again with a perceptual loss (xdenoise/msst_perceptual.py): Mel-Band RoFormer's own loss + PAQM (PERC=paqm,
# default) or + 5 - ViSQOL (PERC=visqol, xdenoise/visqol_torch.py), and the checkpoint chosen on 64 validation pairs by the
# other measure: ViSQOL for PAQM, PAQM for ViSQOL. Same pairs (pairs_x: target x), chunks and settings as ft2
# (slurm/train_melband.sbatch), from ft2's best checkpoint.
#     sbatch slurm/train_perceptual.sbatch                                            PAQM in the loss (run ft2_paqm)
#     sbatch --job-name=ft2_visqol --export=ALL,PERC=visqol slurm/train_perceptual.sbatch     ViSQOL in the loss (ft2_visqol)
#     sbatch --time=00:45:00 --export=ALL,QUICK=1 slurm/train_perceptual.sbatch     quick test: 1 epoch of 20 steps
# Settings (--export=ALL,NAME=value,...): PERC (paqm or visqol), SELECT (visqol, neg_paqm or si_sdr: what chooses;
# default the other measure), RUN (default <FROM>_<PERC>), EPOCHS (12), STEPS (1000), BATCH, PAQM_GAMMA (1: the
# perceptual term weighs as much as the own loss), N_VALID (64), FROM (the run to start from, default ft2), PAIRS
# (default pairs_x, target x; from ft1: PAIRS=/scratch/$USER/xray_denoise/pairs, target h * x, as ft1 was trained).
#     sbatch --job-name=ft1_visqol --export=ALL,PERC=visqol,FROM=ft1,PAIRS=/scratch/$USER/xray_denoise/pairs slurm/train_perceptual.sbatch
# Out of time: submit the same command again, the run continues from its last checkpoint.
# Results: /scratch/$USER/xray_denoise/runs/<RUN>; best and last checkpoints in ~/xray_checkpoints/<RUN>.
# Needs torchpaqm and visqol-python in the project's environment (requirements-train.txt).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH=$PWD:${PYTHONPATH:-}
REPO=$PWD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

QUICK=${QUICK:-0}
export PERC=${PERC:-paqm}
if [ -n "${SELECT:-}" ]; then export SELECT; fi
FROM=${FROM:-ft2}
if [ "$QUICK" = 1 ]; then RUN=${RUN:-${FROM}_${PERC}_quick}; EPOCHS=1; STEPS=20; N_VALID=${N_VALID:-4}; else RUN=${RUN:-${FROM}_$PERC}; fi
EPOCHS=${EPOCHS:-12}
STEPS=${STEPS:-1000}
N_VALID=${N_VALID:-64}
export PAQM_GAMMA=${PAQM_GAMMA:-1.0}
ROOT=${SCRATCH:-/scratch/$USER}/xray_denoise
PAIRS=${PAIRS:-$ROOT/pairs_x}
RESULTS=$ROOT/runs/$RUN
KEEP=$HOME/xray_checkpoints/$RUN
MODELS=$REPO/weights/aufr33
MSS=$REPO/external/Music-Source-Separation-Training

python - <<'EOF'
import torch
if not torch.cuda.is_available():
    raise SystemExit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) does not see the GPU: run slurm/setup.sh")
import xdenoise.perceptual as perceptual
perceptual.PaqmTerm(); perceptual.VisqolTerm(); perceptual.visqol([0.1, -0.1] * 22050, [0.1, -0.1] * 22050)
print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}; torchpaqm and visqol-python found")
EOF
[ -d "$PAIRS/valid" ] || { echo "No pairs in $PAIRS: run slurm/pairs.sbatch first"; exit 1; }
[ -d "$MSS" ] || { echo "No $MSS: run slurm/setup.sh first"; exit 1; }
python -c "from xdenoise.melband import fetch; fetch()"

# N_VALID validation pairs, spread over the datasets (ViSQOL takes ~6 s per clip): links to the pairs' folders
VALID=$ROOT/$(basename "$PAIRS")_valid$N_VALID  # pairs_x_valid64 (target x), pairs_valid64 (target h * x)
if [ ! -d "$VALID" ]; then
    mkdir -p "$VALID"
    ls "$PAIRS/valid" | sort | awk -v n="$N_VALID" 'BEGIN{srand(0)} {a[NR]=$0} END{for(i=0;i<n && i<NR;i++) print a[int(i*NR/n)+1]}' |
        while read -r p; do ln -s "$PAIRS/valid/$p" "$VALID/$p"; done
fi
echo "validation: $(ls "$VALID" | wc -l) pairs in $VALID"

mkdir -p "$RESULTS"
python -m xdenoise.pairs config --base "$MODELS/model_mel_band_roformer_denoise.yaml" --out "$RESULTS/config.yaml" \
    --epochs "$EPOCHS" --steps "$STEPS" ${BATCH:+--batch $BATCH}

if [ -f "$RESULTS/last_mel_band_roformer.ckpt" ]; then
    echo "Run $RUN: continuing from its last checkpoint"
    START=(--start_check_point "$RESULTS/last_mel_band_roformer.ckpt"
           --load_optimizer --load_scheduler --load_epoch --load_best_metric)
else
    FROM_CKPT=$(python -c "from xdenoise.pairs import best_checkpoint; print(best_checkpoint('$HOME/xray_checkpoints/$FROM'))")
    echo "Run $RUN: starting from $FROM_CKPT (its grade on the validation comes first: the number to beat)"
    START=(--start_check_point "$FROM_CKPT" --pre_valid)
fi

( while sleep 1200; do python -m xdenoise.pairs keep --results "$RESULTS" --dest "$KEEP" || true; done ) &
KEEPER=$!
trap 'kill $KEEPER 2>/dev/null || true' EXIT

cd "$MSS"
python "$REPO/xdenoise/msst_perceptual.py" --model_type mel_band_roformer --config_path "$RESULTS/config.yaml" "${START[@]}" \
    --data_path "$PAIRS/train" --dataset_type 4 --valid_path "$VALID" --results_path "$RESULTS" \
    --metrics si_sdr --metric_for_scheduler si_sdr \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" --pin_memory --device_ids 0 2>&1 | tee -a "$RESULTS/train.log"

cd "$REPO"
python -m xdenoise.pairs keep --results "$RESULTS" --dest "$KEEP" --last
cp "$RESULTS/config.yaml" "$KEEP/"
echo "Done. Checkpoints: $KEEP"
