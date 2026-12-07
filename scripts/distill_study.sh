#!/usr/bin/env bash
# k-timestep distillation of the reflowed (2-RF) bridge model (R2Flow's last stage,
# docs/TRAINING.md section 3), adapted to the conditional real->sim model.
#
#   1. couplings from the 2-RF model: 2 noise draws per training pair, 32 Euler steps
#   2. fine-tune the 2-RF model with --k_distil k (t restricted to the k-step grid),
#      pseudo-Huber loss, for k = 1, 2, 4; plus k = 1 on the 1-RF couplings (ablation)
#   3. tools/eval_temporal.py at each model's k (fresh / fixed noise, fixed + EMA),
#      self-mask on, then one RViz bag with every distilled output and the camera
#
#   bash scripts/distill_study.sh        # OUT=logs/temporal/bridge_distill
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-logs/temporal/bridge_distill}
REFLOW=${REFLOW:-logs/temporal/bridge_reflow}
PAIRS=${PAIRS:-r2flow/data/go2w_pseudoreal/20261203T143749/ghost}
MASK=${MASK:-logs/real2sim/self_mask.npz}
IMAGES=${IMAGES:-160000}
EXCLUDE=${EXCLUDE:-ryu,adrian,zac,jinkazama,kenmasters}
mkdir -p "$OUT/slurm"

INIT=$(ls -t "$REFLOW"/train/*/spherical-64x1024/*/models/checkpoint_*.pth | head -1)
echo "init (2-RF bridge): $INIT" | tee "$OUT/README"

PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail; nvidia-smi --query-gpu=name --format=csv,noheader || true;'
LATEST='latest() { ls -t "$1"/*/spherical-64x1024/*/models/checkpoint_*.pth | head -1; };'
SB="--partition=debug --exclude=$EXCLUDE"
GPU="--gres=gpu:nvidia:1 --cpus-per-task=12 --mem=48G --time=12:00:00"
EGPU="--gres=gpu:nvidia:1 --cpus-per-task=8 --mem=48G --time=4:00:00"

DATA=$(sbatch --parsable $SB --job-name=dst-data --array=0-3 --gres=gpu:nvidia:1 --cpus-per-task=8 \
    --mem=32G --time=4:00:00 --output="$OUT/slurm/data-%A_%a.out" \
    --wrap="$PRE python tools/make_reflow_data.py --ckpt $INIT --pairs $PAIRS --out $OUT/data_2rf \
        --steps 32 --draws 2 --seed-base 1500000000 --bf16 --shard \$SLURM_ARRAY_TASK_ID --num-shards 4")

COMMON="--init_ckpt $INIT --dataset go2w_pseudoreal --resolution 64 1024 --projection spherical-64x1024 \
 --min_depth 0.5 --max_depth 30.0 --train_reflectance False --lr 2e-5 --loss_fn pseudo_huber \
 --timestep_distribution uniform --num_images_training $IMAGES --num_images_lr_warmup 4000 \
 --num_steps_checkpoint 5000 --num_steps_logging 5000 --num_workers 8"
TRAIN="accelerate launch --num_processes 1 train.py"
EV="python tools/eval_temporal.py --pairs $PAIRS --bf16 --save-real --self-mask $MASK --out $OUT/eval \
 --methods fresh,fixed,ema"

# name  k  coupling dir  dependency
EVALS=""
submit_run() {
    local name=$1 k=$2 data=$3 dep=$4
    local train eval
    train=$(sbatch --parsable $SB --job-name="dst-$name" $dep $GPU --output="$OUT/slurm/$name-%j.out" \
        --wrap="$PRE $TRAIN $COMMON --sample_dir $data --k_distil $k --output_dir $OUT/$name")
    eval=$(sbatch --parsable $SB --job-name="dst-eval-$name" --dependency=afterok:$train $EGPU \
        --output="$OUT/slurm/eval-$name-%j.out" \
        --wrap="$PRE $LATEST $EV --ckpt \$(latest $OUT/$name) --label distill_${name}_s$k --steps $k")
    EVALS="$EVALS:$eval"
    echo "$name: train=$train eval=$eval"
}
submit_run k1 1 "$OUT/data_2rf" "--dependency=afterok:$DATA"
submit_run k2 2 "$OUT/data_2rf" "--dependency=afterok:$DATA"
submit_run k4 4 "$OUT/data_2rf" "--dependency=afterok:$DATA"
submit_run k1old 1 "$REFLOW/data" ""

BAG=$(sbatch --parsable $SB --job-name=dst-bag --dependency=afterok$EVALS --cpus-per-task=4 --mem=32G \
    --time=2:00:00 --output="$OUT/slurm/bag-%j.out" \
    --wrap="$PRE python tools/temporal_bag.py --out-bag $OUT/rviz_distill_selfmask_cam --self-mask $MASK \
        --outputs cloud_k1=$OUT/eval/distill_k1_s1_real_ema.npz cloud_k2=$OUT/eval/distill_k2_s2_real_ema.npz \
        cloud_k4=$OUT/eval/distill_k4_s4_real_ema.npz \
        cloud_2rf_s2=$REFLOW/eval_selfmask/bridge_reflow_s2_mask_real_ema.npz \
        --camera-bag r2flow/data/rosbags/go2_mocam_loop")
echo "data=$DATA bag=$BAG"
squeue -u "$USER" -o "%.12i %.18j %.9T %R"
