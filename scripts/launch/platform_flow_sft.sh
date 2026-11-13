#!/bin/bash
# 云平台入口：flow 线 SFT（head-only，VLM 冻结，动作头 fp32）。
# 8 卡 × 每卡 batch 8 = 全局 64，30k 步，余弦 lr 1e-4 -> 1e-6，每 2000 步存（15 个 checkpoint ≈ 225 GB）。
#
# 平台任务把这条脚本当启动命令即可：
#   bash scripts/launch/platform_flow_sft.sh
# 需要改参数时用同名环境变量覆盖（GLOBAL_BATCH / MAX_STEPS / HEAD_LR / RUN_NAME ...）。
set -euo pipefail
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT

# 平台整机 8 卡都给这个任务；本机 0-1 是别人的 vLLM、4-7 是 keeper，不要在本机跑这条。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export GLOBAL_BATCH=${GLOBAL_BATCH:-64}      # 8 卡 × 8
export MAX_STEPS=${MAX_STEPS:-30000}
export SAVE_FREQ=${SAVE_FREQ:-2000}
export HEAD_LR=${HEAD_LR:-1e-4}
export LR_SCHEDULE=${LR_SCHEDULE:-cosine}
export MIN_LR=${MIN_LR:-1e-6}
export WANDB_PROJECT=${WANDB_PROJECT:-ddvla-ppo-sft}
export RUN_NAME=${RUN_NAME:-flow-libero4-$(date +%Y%m%d-%H%M%S)}
# 训练结束后自动评测（默认开）：只评 Spatial 的这 5 个点；EVAL_AFTER=0 关闭。
export EVAL_AFTER=${EVAL_AFTER:-1}
export EVAL_STEPS=${EVAL_STEPS:-"2000 4000 8000 16000 30000"}
export EVAL_SUITES=${EVAL_SUITES:-spatial}

# 环境 A 的 torch 2.2 带 NCCL 2.19：在 H200 容器里默认开 NVLS/CUMEM 时，第一次集合通信会报
# "Cuda failure 802 'system not yet initialized'"（2026-11-13 平台任务的实际报错）。关掉即可；
# 这个任务只 all-reduce 动作头（180M）的梯度，关掉 NVLS 对速度没有实际影响。
# 如果仍然 802，再用 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 启动一次（单机 pod 没有 IB）。
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

mkdir -p logs
LOG=logs/$RUN_NAME.launcher.log
echo "run=$RUN_NAME gpus=$CUDA_VISIBLE_DEVICES global_batch=$GLOBAL_BATCH max_steps=$MAX_STEPS"
echo "launcher log: $LOG; train log: runs/sft/$RUN_NAME/train.log"

if ! bash scripts/launch/sft_libero4.sh flow "$@" 2>&1 | tee -a "$LOG"; then
    echo "SFT failed; skipping evaluation" >&2
    exit 1
fi

if [ "$EVAL_AFTER" = 1 ]; then
    echo "=== training done; evaluating steps: $EVAL_STEPS (suites: $EVAL_SUITES)"
    STEPS="$EVAL_STEPS" bash scripts/launch/platform_eval_flow_sft.sh \
        "runs/sft/$RUN_NAME" $EVAL_SUITES 2>&1 | tee -a logs/$RUN_NAME.eval.log
fi
