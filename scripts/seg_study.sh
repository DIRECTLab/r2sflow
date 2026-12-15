#!/usr/bin/env bash
# Sim-trained semantic segmentation on top of the real->sim model.
#
# Needs: <pairs>/labels (tools/label_grid_scans.py + make_render_pairs.py --labels-for) and
# <pairs>/seg_inputs/{inj,r2sim_*} (tools/make_seg_inputs.py).
#
# Every training run (tools/train_seg.py) is evaluated (tools/eval_seg.py) on every test
# input, then tools/summarize_seg.py writes $OUT/summary.md.
#
#   bash scripts/seg_study.sh                 # OUT=logs/seg/study
#   SMOKE=1 bash scripts/seg_study.sh         # 300 iterations, two runs, OUT=logs/seg/smoke
set -euo pipefail
cd "$(dirname "$0")/.."

PAIRS=${PAIRS:-r2flow/data/go2w_pseudoreal/20261203T143749/ghost}
# bowser and zengief (RTX PRO 6000 Blackwell) crashed 6 runs with "illegal memory access"
EXCLUDE=${EXCLUDE:-ryu,adrian,zac,jinkazama,kenmasters,bowser,zengief}
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then OUT=${OUT:-logs/seg/smoke}; ITERS=${ITERS:-300}; EVERY=20; else
    OUT=${OUT:-logs/seg/study}; ITERS=${ITERS:-30000}; EVERY=1; fi
R2S="r2sim_b64_s1 r2sim_teacher_s1 r2sim_teacher_s2 r2sim_b48p8_s1"
TEST_INPUTS="dense,$(echo $R2S | tr ' ' ','),inj,inj+fill"
mkdir -p "$OUT/slurm"

PRE='eval "$(conda shell.bash hook)"; conda activate r2sflow; set -euo pipefail; nvidia-smi --query-gpu=name --format=csv,noheader || true;'
SB="--partition=debug --exclude=$EXCLUDE"
GPU="--gres=gpu:nvidia:1 --cpus-per-task=10 --mem=32G --time=8:00:00"

EVALS=""
# name  extra train_seg args...
run() {
    local name=$1; shift
    local train eval
    train=$(sbatch --parsable $SB --job-name="seg-$name" $GPU --output="$OUT/slurm/$name-%j.out" \
        --wrap="$PRE python tools/train_seg.py --pairs $PAIRS --out $OUT/$name --iters $ITERS $*")
    eval=$(sbatch --parsable $SB --job-name="seg-eval-$name" --dependency=afterok:$train $GPU \
        --output="$OUT/slurm/eval-$name-%j.out" \
        --wrap="$PRE python tools/eval_seg.py --pairs $PAIRS --out $OUT/eval --every $EVERY \
            --runs $name=$OUT/$name/model.pth:$TEST_INPUTS")
    EVALS="$EVALS:$eval"
    echo "$name: train=$train eval=$eval"
}

if [ "$SMOKE" = 1 ]; then
    run dense_s0 --inputs dense
    run sparse_s0 --inputs inj
else
    for s in 0 1 2; do
        run dense_s$s --inputs dense --seed $s
        run r2sim_b64_s$s --inputs r2sim_b64_s1 --seed $s
        run sparse_s$s --inputs inj --seed $s
    done
    run mix_dense_r2sim --inputs dense r2sim_b64_s1
    run dense_dropout --inputs dense dropout
    run r2sim_teacher_s1 --inputs r2sim_teacher_s1
    run r2sim_teacher_s2 --inputs r2sim_teacher_s2
    run r2sim_b48p8 --inputs r2sim_b48p8_s1
    run dense_scratch --inputs dense --pretrained 0
    run dense_r53 --inputs dense --backbone 53
    run r2sim_b64_r53 --inputs r2sim_b64_s1 --backbone 53
    run sparse_r53 --inputs inj --backbone 53
fi

SUM=$(sbatch --parsable $SB --job-name=seg-summary --dependency=afterok$EVALS --cpus-per-task=2 --mem=8G \
    --time=0:20:00 --output="$OUT/slurm/summary-%j.out" \
    --wrap="$PRE python tools/summarize_seg.py $OUT/eval > $OUT/summary.md")
echo "summary=$SUM"
squeue -u "$USER" -o "%.10i %.22j %.9T %R" | head -50
