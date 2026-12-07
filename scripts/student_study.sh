#!/usr/bin/env bash
# Knowledge distillation of the reflowed (2-RF) bridge model into smaller students,
# for on-robot (Jetson) inference.
#
# Each student is a fresh, smaller HDiT trained on the teacher's saved couplings
# (input + noise -> teacher's 32-step output, logs/temporal/bridge_distill/data_2rf):
# it learns the teacher's already-straight flow, so it can run at 1-2 steps.
#
#   name   base ch  blocks   patch   params  batch-16 speedup (RTX 5090)
#   b96    96       2-2-3-3  1x8     44 M    3.7x
#   b64    64       2-2-2-2  1x4     15 M    3.4x
#   b64p8  64       2-2-2-2  1x8     14 M    6.2x
#   b48p8  48       2-2-2-2  1x8      8 M    (smallest)
#
# then tools/eval_temporal.py at 1 and 2 steps (fixed noise, fixed + EMA, self-mask),
# tools/bench_models.py (size / speed / memory) and an RViz bag.
#
#   bash scripts/student_study.sh        # OUT=logs/student/study
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-logs/student/study}
TEACHER_DIR=${TEACHER_DIR:-logs/temporal/bridge_reflow}
DATA=${DATA:-logs/temporal/bridge_distill/data_2rf}
PAIRS=${PAIRS:-r2flow/data/go2w_pseudoreal/20261203T143749/ghost}
MASK=${MASK:-logs/real2sim/self_mask.npz}
IMAGES=${IMAGES:-640000}
EXCLUDE=${EXCLUDE:-ryu,adrian,zac,jinkazama,kenmasters}
mkdir -p "$OUT/slurm"

TEACHER=$(ls -t "$TEACHER_DIR"/train/*/spherical-64x1024/*/models/checkpoint_*.pth | head -1)
echo "teacher (2-RF bridge): $TEACHER" | tee "$OUT/README"
echo "couplings: $DATA" | tee -a "$OUT/README"

PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail; nvidia-smi --query-gpu=name --format=csv,noheader || true;'
LATEST='latest() { ls -t "$1"/*/spherical-64x1024/*/models/checkpoint_*.pth | head -1; };'
SB="--partition=debug --exclude=$EXCLUDE"
GPU="--gres=gpu:nvidia:1 --cpus-per-task=12 --mem=48G --time=12:00:00"
EGPU="--gres=gpu:nvidia:1 --cpus-per-task=8 --mem=48G --time=4:00:00"

COMMON="--sample_dir $DATA --dataset go2w_pseudoreal --resolution 64 1024 --projection spherical-64x1024 \
 --min_depth 0.5 --max_depth 30.0 --train_reflectance False --cond_channels 1 --source bridge --bridge_sigma 0.1 \
 --lr 1e-4 --loss_fn pseudo_huber --timestep_distribution uniform --batch_size 16 \
 --num_images_training $IMAGES --num_images_lr_warmup 16000 --num_steps_checkpoint 5000 --num_steps_logging 2500 \
 --num_workers 10"
TRAIN="accelerate launch --num_processes 1 train.py"
EV="python tools/eval_temporal.py --pairs $PAIRS --bf16 --save-real --self-mask $MASK --out $OUT/eval --methods fixed,ema"

EVALS=""
NAMES=()
submit_student() {
    local name=$1; shift
    local train eval
    train=$(sbatch --parsable $SB --job-name="stu-$name" $GPU --output="$OUT/slurm/$name-%j.out" \
        --wrap="$PRE $TRAIN $COMMON $* --output_dir $OUT/$name")
    eval=$(sbatch --parsable $SB --job-name="stu-eval-$name" --dependency=afterok:$train $EGPU \
        --output="$OUT/slurm/eval-$name-%j.out" \
        --wrap="$PRE $LATEST ck=\$(latest $OUT/$name); $EV --ckpt \$ck --label student_${name}_s1 --steps 1; \
                $EV --ckpt \$ck --label student_${name}_s2 --steps 2")
    EVALS="$EVALS:$eval"
    NAMES+=("$name")
    echo "$name: train=$train eval=$eval"
}
submit_student b96   --base_channels 96 --temb_channels 192 --num_residual_blocks 2 2 3 3 --attn_num_heads 2 4 8 16 --patch_size 1 8
submit_student b64   --base_channels 64 --temb_channels 128 --num_residual_blocks 2 2 2 2 --attn_num_heads 1 2 4 8 --patch_size 1 4
submit_student b64p8 --base_channels 64 --temb_channels 128 --num_residual_blocks 2 2 2 2 --attn_num_heads 1 2 4 8 --patch_size 1 8
submit_student b48p8 --base_channels 48 --temb_channels 96 --num_residual_blocks 2 2 2 2 --attn_num_heads 1 2 4 8 --patch_size 1 8

# Size/speed table, accuracy table (with the teacher's 1- and 2-step results), RViz bag.
BENCH_ARGS="teacher=$TEACHER"
BAG_OUTPUTS="cloud_teacher_s1=$TEACHER_DIR/eval_selfmask/bridge_reflow_s1_mask_real_ema.npz"
for n in "${NAMES[@]}"; do
    BENCH_ARGS="$BENCH_ARGS $n=\$(latest $OUT/$n)"
    BAG_OUTPUTS="$BAG_OUTPUTS cloud_${n}_s1=$OUT/eval/student_${n}_s1_real_ema.npz"
done
REPORT=$(sbatch --parsable $SB --job-name=stu-report --dependency=afterok$EVALS $EGPU \
    --output="$OUT/slurm/report-%j.out" \
    --wrap="$PRE $LATEST python tools/bench_models.py $BENCH_ARGS > $OUT/bench.md; \
        mkdir -p $OUT/compare; cp $OUT/eval/*.json $TEACHER_DIR/eval_selfmask/bridge_reflow_s1_mask.json \
            $TEACHER_DIR/eval_selfmask/bridge_reflow_s2_mask.json $OUT/compare/; \
        python tools/summarize_temporal.py $OUT/compare > $OUT/summary.md; \
        python tools/temporal_bag.py --out-bag $OUT/rviz_students_selfmask_cam --self-mask $MASK \
            --outputs $BAG_OUTPUTS --camera-bag r2flow/data/rosbags/go2_mocam_loop")
echo "report=$REPORT"
squeue -u "$USER" -o "%.12i %.18j %.9T %R"
