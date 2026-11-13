#!/bin/bash
# 云平台入口：把一次 flow SFT run 的 checkpoint 循环评一遍（默认只评 LIBERO-Spatial）。
#
#   usage: bash scripts/launch/platform_eval_flow_sft.sh <sft_run_dir> [suite ...]
#     例：bash scripts/launch/platform_eval_flow_sft.sh \
#           /mnt/workspace/data/jiangxu/ddvla-ppo/runs/sft/flow-libero4-20261113-XXXX
#           （suite 默认 spatial；可写 "spatial object goal 10"，每个 checkpoint 每个 suite 各 500 局）
#   STEPS="2000 4000 8000 16000 30000"  只评这些 step（空 = 全部）
#
# 8 卡（GPUS=0-7，NUM_ENVS=96，须能被 8×PIPE_STAGES 整除）。每个 checkpoint 约 3-4 分钟/500 局，
# 结果在 runs/eval/<run>-step<N>-flow-<suite>/summary.txt，汇总追加到 logs/<run>-eval-<时间>.summary。
set -uo pipefail
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
RUN_DIR=$(realpath ${1:?usage: platform_eval_flow_sft.sh <sft_run_dir> [suite ...]})
shift || true
SUITES=${*:-spatial}

# eval_libero.sh 自己按 GPUS 选卡，并且拒绝一个外部设好的 CUDA_VISIBLE_DEVICES。
unset CUDA_VISIBLE_DEVICES 2>/dev/null || true
export GPUS=${GPUS:-0-7}
export NUM_ENVS=${NUM_ENVS:-96}

cd $ROOT
mkdir -p logs
TAG=$(basename "$RUN_DIR")-eval-$(date +%Y%m%d-%H%M%S)
SUMMARY=logs/$TAG.summary
: > "$SUMMARY"

CHECKPOINTS=$(ls -d "$RUN_DIR"/*--*_chkpt 2>/dev/null | sort -V)
if [ -z "$CHECKPOINTS" ]; then
    echo "no *--*_chkpt directories under $RUN_DIR" >&2
    exit 1
fi

STEPS=${STEPS:-}
for CKPT in $CHECKPOINTS; do
    STEP=$(basename "$CKPT" | sed -E 's/.*--([0-9]+)_chkpt/\1/')
    if [ -n "$STEPS" ]; then
        case " $STEPS " in *" $STEP "*) ;; *) continue ;; esac
    fi
    NAME="$(basename "$RUN_DIR")-step${STEP}-flow-$(echo $SUITES | tr ' ' '-')"
    echo "=== step $STEP -> runs/eval/$NAME"
    if ! RUN_NAME=$NAME bash scripts/launch/eval_libero.sh "$CKPT" flow $SUITES \
            2>&1 | tee -a logs/$NAME.log; then
        echo "step $STEP FAILED (see logs/$NAME.log)" | tee -a "$SUMMARY"
        continue
    fi
    echo "--- step $STEP" >> "$SUMMARY"
    cat runs/eval/$NAME/summary.txt >> "$SUMMARY" 2>/dev/null || true
done

echo "=== summary -> $SUMMARY"
cat "$SUMMARY"
