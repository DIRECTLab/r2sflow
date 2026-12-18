#!/usr/bin/env bash
# Two person detectors for a qualitative real-Go2 comparison, trained without injected
# artifacts (plain sim L2 scans), 64x1024:
#   A  direct: RangeNet21 person segmenter on the sim L2 scan (seg_inputs/inj_clean)
#   B  two-stage: real->sim b64 student (teacher fine-tuned on union_64x1024 without
#      --cond_artifacts, clean couplings) -> RangeNet21 on its 1-step output
#   bash scripts/people_clean.sh            SMOKE=1 for tiny sizes
set -euo pipefail
cd "$(dirname "$0")/.."
SMOKE=${SMOKE:-0}
OUT=logs/people/clean; SFX=""
[ "$SMOKE" = 1 ] && OUT=${OUT}_smoke && SFX=_smoke
PD=r2flow/data/go2w_pseudoreal/people; R=64x1024
BRIDGE=logs/real2sim/20261203T143749/cond_bridge/go2w_pseudoreal/spherical-64x1024/20261203T173705/models/checkpoint_0000400000.pth
if [ "$SMOKE" = 1 ]; then TEACH_IMG=800; STU_IMG=1600; SEG_ITERS=200; LIMIT="--limit 64"
else TEACH_IMG=160000; STU_IMG=640000; SEG_ITERS=30000; LIMIT=""; fi
mkdir -p $OUT/slurm
PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail;'
LATEST='latest() { ls -t "$1"/*/spherical-*/*/models/checkpoint_*.pth | head -1; };'
EX=ryu,adrian,zac,jinkazama,kenmasters,bowser,zengief
GPU="--partition=debug --exclude=$EX --gres=gpu:nvidia:1 --cpus-per-task=12 --mem=48G --time=12:00:00"
SGPU="--partition=debug --exclude=$EX --gres=gpu:nvidia:1 --cpus-per-task=8 --mem=32G --time=4:00:00"
TRAIN="accelerate launch --num_processes 1 train.py"
sub() { local dep=""; [ -n "$2" ] && dep="--dependency=afterok:$2"
    sbatch --parsable --job-name="clean-$1" $3 $dep --output="$OUT/slurm/$1-%j.out" --wrap="$PRE $4"; }
DATA="--dataset go2w_pseudoreal --resolution 64 1024 --projection spherical-$R --min_depth 0.5 --max_depth 30.0 \
 --train_reflectance False --cond_channels 1 --source bridge --bridge_sigma 0.1 --num_workers 10 \
 --num_steps_checkpoint 5000 --num_steps_logging 2500"
NEW=clean${SFX}_s1

inj=$(sub inj "" "$SGPU" "python tools/make_seg_inputs.py --pairs $PD/people_$R --inj-only --inject none --inj-name inj_clean")
segA=$(sub seg-direct "$inj" "$SGPU" "python tools/train_seg.py --pairs $PD/people_$R --task human --inputs inj_clean \
    --iters $SEG_ITERS --seed 0 --out $OUT/seg_direct")
teacher=$(sub teacher "" "$GPU" "$TRAIN $DATA --data_dir $PD/union_$R --init_weights $BRIDGE --lr 2e-5 --batch_size 8 \
    --num_images_training $TEACH_IMG --num_images_lr_warmup 4000 --output_dir $OUT/teacher")
couple=$(sbatch --parsable --job-name=clean-couple $GPU --array=0-1 --dependency=afterok:$teacher \
    --output="$OUT/slurm/couple-%A_%a.out" --wrap="$PRE $LATEST python tools/make_reflow_data.py \
    --ckpt \$(latest $OUT/teacher) --pairs $PD/union_$R --out $OUT/couplings --steps 32 --draws 1 \
    --seed-base 1800000000 --bf16 $LIMIT --shard \$SLURM_ARRAY_TASK_ID --num-shards 2")
student=$(sub student "$couple" "$GPU" "$TRAIN $DATA --sample_dir $OUT/couplings --lr 1e-4 --loss_fn pseudo_huber \
    --timestep_distribution uniform --batch_size 16 --num_images_training $STU_IMG --num_images_lr_warmup 16000 \
    --base_channels 64 --temb_channels 128 --num_residual_blocks 2 2 2 2 --attn_num_heads 1 2 4 8 --patch_size 1 4 \
    --output_dir $OUT/student")
r2s=$(sub r2sim "$student:$inj" "$SGPU" "$LATEST python tools/make_seg_inputs.py --pairs $PD/people_$R \
    --ckpt \$(latest $OUT/student) --name $NEW --steps 1 --bf16 --inject none --inj-name inj_clean")
segB=$(sub seg-r2sim "$r2s" "$SGPU" "python tools/train_seg.py --pairs $PD/people_$R --task human \
    --inputs r2sim_$NEW --iters $SEG_ITERS --seed 0 --out $OUT/seg_r2sim")
TESTS="dense,inj_clean,inj_clean+fill,r2sim_$NEW"
ev=$(sub eval "$segA:$segB" "$SGPU" "python tools/eval_seg.py --pairs $PD/people_$R --out $OUT/eval \
    --runs direct=$OUT/seg_direct/model.pth:$TESTS r2sim=$OUT/seg_r2sim/model.pth:$TESTS; \
    python tools/eval_people_flow.py --pairs $PD/people_$R --out $OUT/flow_eval --name $R --inputs inj_clean r2sim_$NEW")
echo "inj=$inj segA=$segA teacher=$teacher student=$student r2sim=$r2s segB=$segB eval=$ev"
