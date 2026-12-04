#!/usr/bin/env bash
# Temporal-consistency study on the dense-grid real->sim model (Slurm).
#
# All models start from the dense-grid noise model (BASE) and train TRAIN_IMAGES
# more images on the same pairs with l2_ghosts injection:
#   ctrl       plain continuation: separates "more training" from the temporal terms
#   prevcond   + previous output as a second condition channel (option 4)
#   loss1.0    + temporal consistency loss, weight 1.0 (option 5); batch 4 x 2 accumulation
#   loss3.0    + temporal consistency loss, weight 3.0   (current + previous frames fill 32 GB)
#   reflow     2-rectified flow from BASE's own 32-step outputs (fewer steps)
# Then tools/eval_temporal.py runs every model with the inference-time options
# (fresh / fixed noise, warm start, support filter, EMA), so options 1-3 are
# measured on every model and 4-5 against the control.
#
#   bash scripts/temporal_study.sh           # OUT=logs/temporal/<timestamp>
#   OUT=logs/temporal/x SMOKE=1 bash scripts/temporal_study.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-$(date +%Y%m%dT%H%M%S)}
OUT=${OUT:-logs/temporal/${RUN}}
GRID_RUN=${GRID_RUN:-logs/real2sim/20261203T143749}
PAIRS=${PAIRS:-r2flow/data/go2w_pseudoreal/20261203T143749/ghost}
TRAIN_IMAGES=${TRAIN_IMAGES:-160000}
REFLOW_IMAGES=${REFLOW_IMAGES:-160000}
EXCLUDE=${EXCLUDE:-ryu,adrian,zac,jinkazama,kenmasters}
SMOKE=${SMOKE:-0}
EVAL_FRAMES=300; EVAL_REAL=339; REFLOW_LIMIT=""
if [ "$SMOKE" = 1 ]; then
    TRAIN_IMAGES=64; REFLOW_IMAGES=64; EVAL_FRAMES=8; EVAL_REAL=8; REFLOW_LIMIT="--limit 64"
fi
mkdir -p "$OUT/slurm"

PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail; nvidia-smi --query-gpu=name --format=csv,noheader || true;'
LATEST='latest() { ls -t "$1"/*/spherical-64x1024/*/models/checkpoint_*.pth | head -1; };'
BASE=$(ls -t ${GRID_RUN}/cond_noise/*/spherical-64x1024/*/models/checkpoint_*.pth | head -1)
BRIDGE_DIR=${GRID_RUN}/cond_bridge
echo "base: $BASE" | tee "$OUT/README"

submit() {  # submit <name> <sbatch args...> -- <command>
    local name=$1; shift
    local opts=()
    while [ "$1" != "--" ]; do opts+=("$1"); shift; done; shift
    sbatch --parsable --partition=debug --exclude="$EXCLUDE" --job-name="tmp-$name" \
        --output="$OUT/slurm/$name-%j.out" "${opts[@]}" --wrap="$PRE $LATEST $*"
}

CK_EVERY=$(( SMOKE == 1 ? 8 : 5000 ))
COMMON="--dataset go2w_pseudoreal --data_dir ${PAIRS} --resolution 64 1024 --projection spherical-64x1024 \
 --min_depth 0.5 --max_depth 30.0 --train_reflectance False --lr 2e-5 --cond_artifacts l2_ghosts \
 --num_images_training ${TRAIN_IMAGES} --num_images_lr_warmup $(( SMOKE == 1 ? 16 : 4000 )) \
 --num_steps_checkpoint ${CK_EVERY} --num_steps_logging ${CK_EVERY} --num_workers 8 --init_weights ${BASE}"
TRAIN="accelerate launch --num_processes 1 train.py"
GPU="--gres=gpu:nvidia:1 --cpus-per-task=12 --mem=48G --time=12:00:00"

# Poses + previous-frame links (CPU, seconds) and the base model's own 4-step outputs
# for the previous-output channel (skipped if already there).
[ -f "${PAIRS}/temporal.npz" ] || python tools/make_temporal_index.py --pairs "${PAIRS}"
TEACH=""
if [ "$(ls ${PAIRS}/teacher_s4 2>/dev/null | wc -l)" -lt 9205 ]; then
    TEACH=$(submit teacher $GPU -- "python tools/make_teacher_outputs.py --ckpt ${BASE} --pairs ${PAIRS} \
        --out ${PAIRS}/teacher_s4 --steps 4 --bf16")
fi
after() { local ids=() i; for i in "$@"; do [ -n "$i" ] && ids+=("$i"); done
          [ ${#ids[@]} -gt 0 ] && echo "--dependency=afterok:$(IFS=:; echo "${ids[*]}")" || true; }

CTRL=$(submit ctrl $GPU -- "${TRAIN} ${COMMON} --cond_channels 1 --output_dir ${OUT}/ctrl")
PREV=$(submit prevcond $GPU $(after $TEACH) -- "${TRAIN} ${COMMON} --cond_channels 2 --temporal prevcond \
    --temporal_teacher_dir ${PAIRS}/teacher_s4 --output_dir ${OUT}/prevcond")
LOSSB="--batch_size 4 --gradient_accumulation_steps 2"
L03=$(submit loss3.0 $GPU -- "${TRAIN} ${COMMON} ${LOSSB} --cond_channels 1 --temporal loss --temporal_weight 3.0 \
    --output_dir ${OUT}/loss3.0")
L10=$(submit loss1.0 $GPU -- "${TRAIN} ${COMMON} ${LOSSB} --cond_channels 1 --temporal loss --temporal_weight 1.0 \
    --output_dir ${OUT}/loss1.0")
RD=$(sbatch --parsable --partition=debug --exclude="$EXCLUDE" --job-name=tmp-reflow-data --array=0-1 \
    --output="$OUT/slurm/reflow-data-%A_%a.out" --gres=gpu:nvidia:1 --cpus-per-task=8 --mem=32G --time=4:00:00 \
    --wrap="$PRE python tools/make_reflow_data.py --ckpt ${BASE} --pairs ${PAIRS} --out ${OUT}/reflow_data \
        --steps 32 --bf16 ${REFLOW_LIMIT} --shard \$SLURM_ARRAY_TASK_ID --num-shards 2")
RF=$(submit reflow $GPU --dependency=afterok:$RD -- "${TRAIN} --init_ckpt ${BASE} --sample_dir ${OUT}/reflow_data \
    --dataset go2w_pseudoreal --resolution 64 1024 --projection spherical-64x1024 --min_depth 0.5 --max_depth 30.0 \
    --train_reflectance False --lr 2e-5 --num_images_training ${REFLOW_IMAGES} \
    --num_images_lr_warmup $(( SMOKE == 1 ? 16 : 4000 )) --num_steps_checkpoint ${CK_EVERY} \
    --num_steps_logging ${CK_EVERY} --num_workers 8 --output_dir ${OUT}/reflow")

EV="python tools/eval_temporal.py --pairs ${PAIRS} --bf16 --max-frames ${EVAL_FRAMES} --max-real ${EVAL_REAL} \
    --save-real --out ${OUT}/eval"
EGPU="--gres=gpu:nvidia:1 --cpus-per-task=8 --mem=48G --time=6:00:00"
ALL="fresh,fixed,warm:0.3,warm:0.5,warm:0.7,filter,ema"
submit eval-base $EGPU -- "${EV} --ckpt ${BASE} --label base_s4 --methods ${ALL} && \
    ${EV} --ckpt ${BASE} --label base_s8 --steps 8 --methods fresh,fixed,filter" >/dev/null
submit eval-ctrl $EGPU --dependency=afterok:$CTRL -- "${EV} --ckpt \$(latest ${OUT}/ctrl) --label ctrl_s4 \
    --methods fresh,fixed,warm:0.5,filter,ema" >/dev/null
submit eval-prevcond $EGPU --dependency=afterok:$PREV -- "${EV} --ckpt \$(latest ${OUT}/prevcond) \
    --label prevcond_s4 --methods fresh,fixed,warm:0.5,filter,ema" >/dev/null
for L in loss3.0 loss1.0; do
    J=$([ $L = loss3.0 ] && echo $L03 || echo $L10)
    submit eval-$L $EGPU --dependency=afterok:$J -- "${EV} --ckpt \$(latest ${OUT}/$L) --label ${L}_s4 \
        --methods fresh,fixed,warm:0.5,filter,ema" >/dev/null
done
submit eval-reflow $EGPU --dependency=afterok:$RF -- "${EV} --ckpt \$(latest ${OUT}/reflow) --label reflow_s2 \
    --steps 2 --warm-steps 1 --methods fresh,fixed,warm:0.5,filter,ema && \
    ${EV} --ckpt \$(latest ${OUT}/reflow) --label reflow_s4 --methods fresh,fixed,filter" >/dev/null
if compgen -G "${BRIDGE_DIR}/*/spherical-64x1024/*/models/checkpoint_*.pth" >/dev/null || squeue -h -n r2s-cond_bridge | grep -q .; then
    BR=$(squeue -h -n r2s-cond_bridge -o %i | head -1)
    submit eval-bridge $EGPU ${BR:+--dependency=afterany:$BR} -- "${EV} --ckpt \$(latest ${BRIDGE_DIR}) \
        --label bridge_s4 --methods fresh,fixed,filter,ema" >/dev/null
fi
echo "submitted to $OUT: teacher=${TEACH:-skip} ctrl=$CTRL prevcond=$PREV loss3.0=$L03 loss1.0=$L10 reflow=$RD/$RF"
squeue -u "$USER" -o "%.12i %.22j %.9T %R"
