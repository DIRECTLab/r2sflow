#!/usr/bin/env bash
# Ghost removal study: conditional flow model vs classify-and-delete on labelled real
# multi-return lidar (tools/ghost_pairs.py; Ghost-FWL, 3DRef).
#
# Per arm (dataset x input, input = strong: r1 only, dual: r1 + r2):
#   teacher   bridge flow r1 -> clean, from the KITTI-360 R2Flow weights (patch / channels adapted)
#   couple    its 32-step outputs on the train frames (tools/make_reflow_data.py, 4 shards)
#   student   1-step b64 on those couplings (as the people study)
#   seg       RangeNet21 classifier, 3 seeds (tools/train_ghost_seg.py)
#   eval      identity, oracle, classifier seeds, teacher 4 / 32 steps, student 1 step
#             (tools/eval_ghost.py) on the official / held-out test frames
# then tools/bench_models.py and tools/summarize_ghost.py -> $OUT/summary.md.
#
#   ARMS="fwl_strong fwl_dual" bash scripts/ghost_study.sh
#   ARMS="ref_ouster_strong ref_hesai_strong ref_hesai_dual" bash scripts/ghost_study.sh
#   SMOKE=1 ARMS=fwl_strong bash scripts/ghost_study.sh      # tiny sizes
set -euo pipefail
cd "$(dirname "$0")/.."

SMOKE=${SMOKE:-0}
ARMS=${ARMS:-fwl_strong fwl_dual}
AFTER=${AFTER:-}
OUT=${OUT:-logs/ghost/study}
[ "$SMOKE" = 1 ] && OUT=${OUT}_smoke
if [ "$SMOKE" = 1 ]; then
    TEACH_IMG=400; STU_IMG=800; SEG_ITERS=100; LIMIT="--limit 32"; SEG_LIMIT="--limit 64"; SEEDS="0"; EVAL_LIMIT="--limit 16"
else
    TEACH_IMG=${TEACH_IMG:-800000}; STU_IMG=${STU_IMG:-640000}; SEG_ITERS=${SEG_ITERS:-30000}
    LIMIT=""; SEG_LIMIT=""; SEEDS=${SEEDS:-"0 1 2"}; EVAL_LIMIT=""
fi
mkdir -p "$OUT/slurm"

# GPU nodes: bowser / zengief crash jobs (illegal memory access); jinkazama / kenmasters
# have no CUDA GPU.
EXCLUDE=${EXCLUDE:-bowser,zengief,jinkazama,kenmasters}
PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail; nvidia-smi --query-gpu=name --format=csv,noheader || true;'
LATEST='latest() { ls -t "$1"/*/spherical-*/*/models/checkpoint_*.pth | head -1; };'
GPU="--partition=debug --exclude=$EXCLUDE --gres=gpu:nvidia:1 --cpus-per-task=8 --mem=26G --time=24:00:00"
SGPU="--partition=debug --exclude=$EXCLUDE --gres=gpu:nvidia:1 --cpus-per-task=8 --mem=26G --time=8:00:00"
TRAIN="accelerate launch --num_processes 1 train.py"

sub() {  # sub <name> <deps> <resources> <command> -> job id
    local name=$1 deps=$2 res=$3 cmd=$4 dep=""
    deps=$(echo "$deps" | tr -s ':' | sed 's/^://; s/:$//')
    [ -n "$deps" ] && dep="--dependency=afterok:$deps"
    sbatch --parsable --job-name="gh-$name" $res $dep --output="$OUT/slurm/$name-%j.out" --wrap="$PRE $cmd"
}

# arm <tag> -> dataset key, pair root, input, resolution, patch, depth range
arm_cfg() {
    case $1 in
        fwl_strong) echo "ghostfwl r2flow/data/ghost/fwl_pairs strong 512 416 4 4 0.3 101" ;;
        fwl_dual)   echo "ghostfwl r2flow/data/ghost/fwl_pairs dual 512 416 4 4 0.3 101" ;;
        # 3DRef (indoor, ranges 0.5-25 m). The Ouster OS0 almost never reports a second
        # return behind a ghost (0.2% recoverable), so it gets only the strong arm.
        ref_ouster_strong) echo "3dref_ouster r2flow/data/ghost/ref_pairs_ouster strong 128 1024 2 4 0.3 30" ;;
        ref_hesai_strong)  echo "3dref_hesai r2flow/data/ghost/ref_pairs_hesai strong 64 600 1 3 0.3 30" ;;
        ref_hesai_dual)    echo "3dref_hesai r2flow/data/ghost/ref_pairs_hesai dual 64 600 1 3 0.3 30" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

EVAL_JOBS=""; BENCH_ARGS=""; STU_DEPS=""
for A in $ARMS; do
    read -r DS ROOT INPUT H W P1 P2 DMIN DMAX <<< "$(arm_cfg $A)"
    CC=$([ "$INPUT" = dual ] && echo 2 || echo 1)
    PAIRS=$ROOT/$INPUT
    D=$OUT/$A
    DATA="--dataset $DS --data_dir $PAIRS --resolution $H $W --projection spherical-${H}x${W} \
 --min_depth $DMIN --max_depth $DMAX --train_reflectance False --cond_channels $CC --source bridge \
 --bridge_sigma 0.1 --patch_size $P1 $P2 --num_workers 8 --num_steps_checkpoint 10000 --num_steps_logging 5000"
    # Resume: continue from the latest teacher checkpoint (e.g. after a node failure).
    INIT=r2flow-kitti360-1rf; IMG=$TEACH_IMG; WARM=$(( SMOKE == 1 ? 16 : 8000 ))
    LAST=$(ls -t $D/teacher/*/spherical-*/*/models/checkpoint_*.pth 2>/dev/null | head -1 || true)
    if [ -n "$LAST" ]; then
        DONE=$((10#$(basename "$LAST" .pth | sed 's/checkpoint_//')))
        INIT=$LAST; IMG=$(( TEACH_IMG - DONE )); WARM=800
        echo "$A: resuming teacher from $LAST ($DONE images done, $IMG to go)"
    fi
    teacher=$(sub "$A-teacher" "${AFTER//,/:}" "$GPU" \
        "$TRAIN $DATA --init_weights $INIT --lr 1e-4 --batch_size 8 \
         --num_images_training $IMG --num_images_lr_warmup $WARM --output_dir $D/teacher")
    couple=$(sbatch --parsable --job-name="gh-$A-couple" $SGPU --array=0-3 --dependency=afterok:$teacher \
        --output="$OUT/slurm/$A-couple-%A_%a.out" \
        --wrap="$PRE $LATEST python tools/make_reflow_data.py --ckpt \$(latest $D/teacher) --pairs $PAIRS \
            --out $D/couplings --steps 32 --draws 1 --seed-base 1900000000 --bf16 $LIMIT \
            --shard \$SLURM_ARRAY_TASK_ID --num-shards 4")
    student=$(sub "$A-student" "$couple" "$GPU" \
        "$TRAIN $DATA --sample_dir $D/couplings --lr 1e-4 --loss_fn pseudo_huber --timestep_distribution uniform \
         --batch_size 16 --num_images_training $STU_IMG --num_images_lr_warmup $(( SMOKE == 1 ? 16 : 16000 )) \
         --base_channels 64 --temb_channels 128 --num_residual_blocks 2 2 2 2 --attn_num_heads 1 2 4 8 \
         --output_dir $D/student")
    SEGJ=""; SEGM=""
    for s in $SEEDS; do
        j=$(sub "$A-seg-s$s" "${AFTER//,/:}" "$SGPU" \
            "python tools/train_ghost_seg.py --pairs $PAIRS --dataset $DS --iters $SEG_ITERS --seed $s $SEG_LIMIT \
             --out $D/seg_s$s")
        SEGJ="$SEGJ:$j"; SEGM="$SEGM seg_s$s=seg:$D/seg_s$s/model.pth"
    done
    ev=$(sub "$A-eval" "$student:$SEGJ" "$SGPU" \
        "$LATEST python tools/eval_ghost.py --root $ROOT --arm $INPUT --dataset $DS --out $D/eval $EVAL_LIMIT \
         --methods identity oracle $SEGM teacher_4=flow:\$(latest $D/teacher):4 teacher_32=flow:\$(latest $D/teacher):32 \
             student_1=flow:\$(latest $D/student):1")
    EVAL_JOBS="$EVAL_JOBS:$ev"; STU_DEPS="$STU_DEPS:$student:$teacher"
    BENCH_ARGS="$BENCH_ARGS teacher_$A=\$(latest $D/teacher) student_$A=\$(latest $D/student) rangenet21_$A=rangenet:21:${H}x${W}"
    echo "$A: teacher=$teacher couple=$couple student=$student seg=${SEGJ#:} eval=$ev"
done

BENCH=$(sub bench "$STU_DEPS" "$SGPU" "$LATEST python tools/bench_models.py $BENCH_ARGS | grep -E \"^(\\||GPU|$)\" > $OUT/bench_${ARMS// /_}.md")
SUMMARY=$(sbatch --parsable --job-name=gh-summary --partition=debug --cpus-per-task=2 --mem=8G --time=0:30:00 \
    --dependency=afterany:$(echo "${EVAL_JOBS}:$BENCH" | tr -s ':' | sed 's/^://') --output="$OUT/slurm/summary-%j.out" \
    --wrap="$PRE python tools/summarize_ghost.py --out $OUT")
echo "bench=$BENCH summary=$SUMMARY"
