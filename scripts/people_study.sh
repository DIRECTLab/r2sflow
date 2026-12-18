#!/usr/bin/env bash
# People study: animated people in the hospital sim (../lidargen --people), a real->sim
# flow model that keeps them, a human segmenter on its output, and the same chain on
# coarser grids for the robot's compute budget.
#
# Stages (STAGES, default all three; each waits on what it needs via Slurm dependencies):
#
#   data  label the people replay (tools/label_grid_scans.py, person class from the logged
#         character roots), build pairs at every resolution for the people replay and the
#         old people-free replay (tools/make_render_pairs.py --decimate), and merge
#         them (tools/merge_pairs.py): union_<res> = old + people.
#   main  64x1024, the deployment chain: fine-tune the 1-RF bridge on union_64x1024
#         (teacher), save its 32-step couplings, train the b64 student on them (a
#         reflowed student, 1 step), then the human segmenter study on people_64x1024:
#         segmenters trained on dense / r2sim / sparse (inj) / dropout inputs, tested on
#         every input including a shifted sensor (l2_harsh) no model saw in training.
#   res   64x512, 32x1024, 32x512: the same teacher -> couplings -> b64 student chain
#         (the teacher starts from the 64x1024 1-RF bridge, positional table resized),
#         then r2sim and sparse segmenters at that resolution.
#
# Then tools/eval_people_flow.py (do people survive translation?), tools/bench_models.py
# (cost per resolution) and tools/summarize_people.py -> $OUT/summary.md.
#
#   AFTER=<replay job id> bash scripts/people_study.sh            # full run
#   SMOKE=1 STAGES="main res" bash scripts/people_study.sh         # tiny sizes, after data
set -euo pipefail
cd "$(dirname "$0")/.."

SMOKE=${SMOKE:-0}
STAGES=${STAGES:-data main res}
AFTER=${AFTER:-}
OUT=${OUT:-logs/people/study}
SFX=""
if [ "$SMOKE" = 1 ]; then OUT=${OUT}_smoke; SFX=_smoke; fi
PD=${PD:-r2flow/data/go2w_pseudoreal/people}
PEOPLE_REPLAY=r2flow/data/rosbags/people_grid_replay
OLD_REPLAY=r2flow/data/rosbags/simulated_l2_grid_replay
OLD_PAIRS=r2flow/data/go2w_pseudoreal/20261203T143749/ghost
BRIDGE=logs/real2sim/20261203T143749/cond_bridge/go2w_pseudoreal/spherical-64x1024/20261203T173705/models/checkpoint_0000400000.pth
OLD_B64=logs/student/study/b64/go2w_pseudoreal/spherical-64x1024/20261205T162533/models/checkpoint_0000640000.pth
MESH=logs/seg/hospital_mesh.npz
EXCLUDE=${EXCLUDE:-ryu,adrian,zac,jinkazama,kenmasters,bowser,zengief}
CPU_EXCLUDE=${CPU_EXCLUDE:-ryu,adrian,zac,jinkazama,kenmasters}
if [ "$SMOKE" = 1 ]; then
    TEACH_IMG=800; STU_IMG=1600; SEG_ITERS=200; LIMIT="--limit 64"; SEEDS2="0"
else
    TEACH_IMG=${TEACH_IMG:-160000}; STU_IMG=${STU_IMG:-640000}; SEG_ITERS=${SEG_ITERS:-30000}; LIMIT=""; SEEDS2="0 1"
fi
mkdir -p "$OUT/slurm" "$PD"

PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail; nvidia-smi --query-gpu=name --format=csv,noheader || true;'
LATEST='latest() { ls -t "$1"/*/spherical-*/*/models/checkpoint_*.pth | head -1; };'
GPU="--partition=debug --exclude=$EXCLUDE --gres=gpu:nvidia:1 --cpus-per-task=12 --mem=48G --time=12:00:00"
SGPU="--partition=debug --exclude=$EXCLUDE --gres=gpu:nvidia:1 --cpus-per-task=8 --mem=32G --time=4:00:00"
CPU="--partition=debug --exclude=$CPU_EXCLUDE --cpus-per-task=12 --mem=40G --time=6:00:00"
TRAIN="accelerate launch --num_processes 1 train.py"

# sub <name> <deps (colon list or empty)> <resources> <command> -> prints the job id
sub() {
    local name=$1 deps=$2 res=$3 cmd=$4 dep=""
    deps=$(echo "$deps" | tr -s ':' | sed 's/^://; s/:$//')
    [ -n "$deps" ] && dep="--dependency=afterok:$deps"
    sbatch --parsable --job-name="ppl-$name" $res $dep --output="$OUT/slurm/$name-%j.out" --wrap="$PRE $cmd"
}

declare -A RES_DEC=([64x1024]="1 1" [64x512]="1 2" [32x1024]="2 1" [32x512]="2 2")
declare -A UNION_JOB PEOPLE_JOB
ALL_RES="64x1024 64x512 32x1024 32x512"

# ---------------------------------------------------------------- data
if [[ " $STAGES " == *" data "* ]]; then
    LABEL=$(sub label "${AFTER//,/:}" "--partition=debug --exclude=$CPU_EXCLUDE --cpus-per-task=12 --mem=24G --time=4:00:00" "python tools/label_grid_scans.py --mesh $MESH --replay-dir $PEOPLE_REPLAY --workers 12")
    for R in $ALL_RES; do
        D=${RES_DEC[$R]}
        PEOPLE_JOB[$R]=$(sub "pairs-people-$R" "$LABEL" "$CPU" \
            "python tools/make_render_pairs.py --target grid --replay-dir $PEOPLE_REPLAY --out $PD/people_$R --decimate $D --workers 10; \
             python tools/make_render_pairs.py --target grid --replay-dir $PEOPLE_REPLAY --out /dev/null --labels-for $PD/people_$R --decimate $D --workers 10")
        if [ "$R" = 64x1024 ]; then
            OLD=$OLD_PAIRS; OLDJ=""
        else
            OLD=$PD/old_$R
            OLDJ=$(sub "pairs-old-$R" "" "$CPU" \
                "python tools/make_render_pairs.py --target grid --replay-dir $OLD_REPLAY --out $OLD --decimate $D --workers 10; \
                 python tools/make_render_pairs.py --target grid --replay-dir $OLD_REPLAY --out /dev/null --labels-for $OLD --decimate $D --workers 10")
        fi
        UNION_JOB[$R]=$(sub "merge-$R" "${PEOPLE_JOB[$R]}:$OLDJ" "--partition=debug --exclude=$CPU_EXCLUDE --cpus-per-task=2 --mem=8G --time=1:00:00" \
            "python tools/merge_pairs.py $OLD $PD/people_$R --out $PD/union_$R --prefixes o_ p_")
    done
    echo "data: label=$LABEL people=${PEOPLE_JOB[*]} union=${UNION_JOB[*]}"
fi

# ---------------------------------------------------------------- flow chain per resolution
# flow_chain <res> -> sets STUDENT_JOB (student trained) and INJ_JOB (inj inputs written)
declare -A STUDENT_JOB INJ_JOB R2SIM_JOB
flow_chain() {
    local R=$1 H=${1%x*} W=${1#*x}
    local DATA="--dataset go2w_pseudoreal --resolution $H $W --projection spherical-$R --min_depth 0.5 --max_depth 30.0 \
 --train_reflectance False --cond_channels 1 --source bridge --bridge_sigma 0.1 --num_workers 10 \
 --num_steps_checkpoint 5000 --num_steps_logging 2500"
    local teacher couple student inj r2s
    teacher=$(sub "teacher-$R" "${UNION_JOB[$R]:-}" "$GPU" \
        "$TRAIN $DATA --data_dir $PD/union_$R --init_weights $BRIDGE --cond_artifacts l2_ghosts --lr 2e-5 \
         --batch_size 8 --num_images_training $TEACH_IMG --num_images_lr_warmup $(( SMOKE == 1 ? 16 : 4000 )) \
         --output_dir $OUT/teacher_$R")
    couple=$(sbatch --parsable --job-name="ppl-couple-$R" $GPU --array=0-1 --dependency=afterok:$teacher \
        --output="$OUT/slurm/couple-$R-%A_%a.out" \
        --wrap="$PRE $LATEST python tools/make_reflow_data.py --ckpt \$(latest $OUT/teacher_$R) --pairs $PD/union_$R \
            --out $OUT/couplings_$R --steps 32 --draws 1 --seed-base 1700000000 --bf16 $LIMIT \
            --shard \$SLURM_ARRAY_TASK_ID --num-shards 2")
    student=$(sub "student-$R" "$couple" "$GPU" \
        "$TRAIN $DATA --sample_dir $OUT/couplings_$R --lr 1e-4 --loss_fn pseudo_huber --timestep_distribution uniform \
         --batch_size 16 --num_images_training $STU_IMG --num_images_lr_warmup $(( SMOKE == 1 ? 16 : 16000 )) \
         --base_channels 64 --temb_channels 128 --num_residual_blocks 2 2 2 2 --attn_num_heads 1 2 4 8 --patch_size 1 4 \
         --output_dir $OUT/student_$R")
    inj=$(sub "inj-$R" "${PEOPLE_JOB[$R]:-}" "$SGPU" \
        "python tools/make_seg_inputs.py --pairs $PD/people_$R --inj-only; \
         python tools/make_seg_inputs.py --pairs $PD/people_$R --inj-only --inject l2_harsh --inj-name inj_harsh")
    r2s=$(sub "r2sim-$R" "$student:$inj" "$SGPU" \
        "$LATEST ck=\$(latest $OUT/student_$R); \
         python tools/make_seg_inputs.py --pairs $PD/people_$R --ckpt \$ck --name new_${R}${SFX}_s1 --steps 1 --bf16; \
         python tools/make_seg_inputs.py --pairs $PD/people_$R --ckpt \$ck --name new_${R}${SFX}_harsh_s1 --steps 1 --bf16 \
             --inject l2_harsh --inj-name inj_harsh")
    STUDENT_JOB[$R]=$student; INJ_JOB[$R]=$inj; R2SIM_JOB[$R]=$r2s
}

# seg_arm <res> <arm name> <inputs> <deps> <seed> -> echoes the training job id
seg_arm() {
    local R=$1 name=$2 inputs=$3 deps=$4 seed=$5 j
    j=$(sub "seg-$R-$name-s$seed" "$deps" "$SGPU" \
        "python tools/train_seg.py --pairs $PD/people_$R --task human --inputs $inputs --iters $SEG_ITERS \
         --seed $seed --out $OUT/seg_$R/${name}_s$seed")
    echo "$j"
}

EVAL_JOBS=""
seg_eval() {  # seg_eval <res> <name> <deps> <test inputs>
    local R=$1 name=$2 deps=$3 tests=$4 j
    j=$(sub "segeval-$R-$name" "$deps" "$SGPU" \
        "python tools/eval_seg.py --pairs $PD/people_$R --out $OUT/seg_$R/eval --runs $name=$OUT/seg_$R/$name/model.pth:$tests")
    EVAL_JOBS="$EVAL_JOBS:$j"
}

if [[ " $STAGES " == *" main "* ]]; then
    R=64x1024
    flow_chain $R
    old=$(sub "r2sim-old-$R" "${INJ_JOB[$R]}" "$SGPU" \
        "python tools/make_seg_inputs.py --pairs $PD/people_$R --ckpt $OLD_B64 --name old_s1 --steps 1 --bf16; \
         python tools/make_seg_inputs.py --pairs $PD/people_$R --ckpt $OLD_B64 --name old_harsh_s1 --steps 1 --bf16 \
             --inject l2_harsh --inj-name inj_harsh")
    NEW=r2sim_new_${R}${SFX}_s1
    TESTS="dense,$NEW,r2sim_old_s1,inj,inj+fill,inj_harsh+fill,r2sim_new_${R}${SFX}_harsh_s1,r2sim_old_harsh_s1"
    ALLIN="${R2SIM_JOB[$R]}:$old"
    for s in $SEEDS2; do
        for arm in "dense:dense:${INJ_JOB[$R]}" "r2sim:$NEW:${R2SIM_JOB[$R]}" "sparse:inj:${INJ_JOB[$R]}"; do
            IFS=: read -r name inputs dep <<< "$arm"
            j=$(seg_arm $R $name "$inputs" "$dep" $s)
            seg_eval $R ${name}_s$s "$j:$ALLIN" "$TESTS"
        done
    done
    j=$(seg_arm $R dropout dropout "${INJ_JOB[$R]}" 0)
    seg_eval $R dropout_s0 "$j:$ALLIN" "$TESTS"
    FLOW_EVAL=$(sub "floweval-$R" "$ALLIN" "--partition=debug --exclude=$CPU_EXCLUDE --cpus-per-task=4 --mem=16G --time=2:00:00" \
        "python tools/eval_people_flow.py --pairs $PD/people_$R --out $OUT/flow_eval --name $R \
         --inputs inj inj_harsh $NEW r2sim_old_s1 r2sim_new_${R}${SFX}_harsh_s1 r2sim_old_harsh_s1")
    EVAL_JOBS="$EVAL_JOBS:$FLOW_EVAL"
    echo "main: student=${STUDENT_JOB[$R]} r2sim=${R2SIM_JOB[$R]} old=$old"
fi

if [[ " $STAGES " == *" res "* ]]; then
    for R in ${RES_LIST:-64x512 32x1024 32x512}; do
        flow_chain $R
        NEW=r2sim_new_${R}${SFX}_s1
        TESTS="dense,$NEW,inj+fill,inj_harsh+fill,r2sim_new_${R}${SFX}_harsh_s1"
        j=$(seg_arm $R r2sim "$NEW" "${R2SIM_JOB[$R]}" 0)
        seg_eval $R r2sim_s0 "$j:${R2SIM_JOB[$R]}" "$TESTS"
        j=$(seg_arm $R sparse inj "${INJ_JOB[$R]}" 0)
        seg_eval $R sparse_s0 "$j:${R2SIM_JOB[$R]}" "$TESTS"
        FLOW_EVAL=$(sub "floweval-$R" "${R2SIM_JOB[$R]}" "--partition=debug --exclude=$CPU_EXCLUDE --cpus-per-task=4 --mem=16G --time=2:00:00" \
            "python tools/eval_people_flow.py --pairs $PD/people_$R --out $OUT/flow_eval --name $R \
             --inputs inj inj_harsh $NEW r2sim_new_${R}${SFX}_harsh_s1")
        EVAL_JOBS="$EVAL_JOBS:$FLOW_EVAL"
        echo "res $R: student=${STUDENT_JOB[$R]} r2sim=${R2SIM_JOB[$R]}"
    done
fi

# ---------------------------------------------------------------- bench + summary
if [[ " $STAGES " == *" main "* || " $STAGES " == *" res "* ]]; then
    BENCH_ARGS=""
    STU_DEPS=""
    for R in $ALL_RES; do
        [ -n "${STUDENT_JOB[$R]:-}" ] || continue
        STU_DEPS="$STU_DEPS:${STUDENT_JOB[$R]}"
        BENCH_ARGS="$BENCH_ARGS student_$R=\$(latest $OUT/student_$R) rangenet21_$R=rangenet:21:$R"
    done
    BENCH=$(sub bench "$STU_DEPS" "$SGPU" "$LATEST python tools/bench_models.py teacher_64x1024=$BRIDGE $BENCH_ARGS | grep -E \"^(\\||GPU|$)\" > $OUT/bench.md")
    SUMMARY=$(sbatch --parsable --job-name=ppl-summary --partition=debug --exclude=$CPU_EXCLUDE --cpus-per-task=2 --mem=8G \
        --time=0:30:00 --dependency=afterany:$(echo "${EVAL_JOBS}:$BENCH" | tr -s ':' | sed 's/^://') --output="$OUT/slurm/summary-%j.out" \
        --wrap="$PRE python tools/summarize_people.py --out $OUT")
    echo "bench=$BENCH summary=$SUMMARY"
fi
