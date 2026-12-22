#!/usr/bin/env bash
# Two-stage ghost removal on the trained ghost-study models (scripts/ghost_study.sh):
# the classifier deletes ghosts, the flow model rebuilds the surface at the deleted pixels
# (tools/eval_ghost.py twostage:...). No training; adds methods to each arm's eval json.
#
# Per arm:  2stage_t32_s{0,1,2}      classifier seed s + teacher, 32 steps
#           2stage_t32near_s{0,1,2}  same, only fills in front of the ghost
#           2stage_stu_s{0,1,2}      classifier seed s + 1-step student (deployable)
#           2stage_stunear_s{0,1,2}
#           2stage_oracle_t32 / 2stage_oracle_stu   true ghost mask (upper bound)
#
#   bash scripts/ghost_twostage.sh            # SMOKE=1: 16 frames, written to eval_smoke/
set -euo pipefail
cd "$(dirname "$0")/.."

SMOKE=${SMOKE:-0}
ARMS=${ARMS:-fwl_strong fwl_dual ref_ouster_strong ref_hesai_strong ref_hesai_dual}
OUT=${OUT:-logs/ghost/study}
EXCLUDE=${EXCLUDE:-bowser,zengief,jinkazama,kenmasters}
GPU="--partition=debug --exclude=$EXCLUDE --gres=gpu:nvidia:1 --cpus-per-task=8 --mem=26G --time=8:00:00"
PRE='eval "$("${CONDA_EXE:-conda}" shell.bash hook)"; conda activate r2sflow; set -euo pipefail;
latest() { ls -t "$1"/*/spherical-*/*/models/checkpoint_*.pth | head -1; };'
EVAL_DIR=eval; EXTRA=""
[ "$SMOKE" = 1 ] && { EVAL_DIR=eval_smoke; EXTRA="--limit 16 --every 4"; }

arm_cfg() {  # tag -> dataset, pair root, input
    case $1 in
        fwl_strong) echo "ghostfwl r2flow/data/ghost/fwl_pairs strong" ;;
        fwl_dual)   echo "ghostfwl r2flow/data/ghost/fwl_pairs dual" ;;
        ref_ouster_strong) echo "3dref_ouster r2flow/data/ghost/ref_pairs_ouster strong" ;;
        ref_hesai_strong)  echo "3dref_hesai r2flow/data/ghost/ref_pairs_hesai strong" ;;
        ref_hesai_dual)    echo "3dref_hesai r2flow/data/ghost/ref_pairs_hesai dual" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

JOBS=""
for A in $ARMS; do
    read -r DS ROOT INPUT <<< "$(arm_cfg $A)"
    D=$OUT/$A
    M=""
    for s in 0 1 2; do
        S=$D/seg_s$s/model.pth
        M="$M 2stage_t32_s$s=twostage:$S:\$T:32 2stage_t32near_s$s=twostage:$S:\$T:32:near"
        M="$M 2stage_stu_s$s=twostage:$S:\$U:1 2stage_stunear_s$s=twostage:$S:\$U:1:near"
    done
    M="$M 2stage_oracle_t32=twostage:oracle:\$T:32 2stage_oracle_stu=twostage:oracle:\$U:1"
    j=$(sbatch --parsable --job-name="gh2-$A" $GPU --output="$OUT/slurm/$A-twostage-%j.out" \
        --wrap="$PRE T=\$(latest $D/teacher); U=\$(latest $D/student);
            python tools/eval_ghost.py --root $ROOT --arm $INPUT --dataset $DS --out $D/$EVAL_DIR $EXTRA \
            --fig-tag twostage --methods identity oracle seg_s0=seg:$D/seg_s0/model.pth $M")
    echo "$A: $j"; JOBS="$JOBS:$j"
done
[ "$SMOKE" = 1 ] && exit 0
S=$(sbatch --parsable --job-name=gh2-summary --partition=debug --cpus-per-task=2 --mem=8G --time=0:30:00 \
    --dependency=afterany${JOBS} --output="$OUT/slurm/summary-twostage-%j.out" \
    --wrap="$PRE python tools/summarize_ghost.py --out $OUT")
echo "summary=$S"
