#!/bin/bash
# 平台任务入口（8 卡）：弱起点 E0 5k 在 LIBERO-Spatial 上做 fp16 全参数 PPO，96 个 epoch。
# 除精度外与 run3（runs/libero_spatial_ppo_ddvla-20261105-212143，bf16，48 epoch 到 97.3%）一致：任务均匀采样、
# 自适应 lr（target 0.08，起始 5e-7，max 2e-6）、每 epoch 4 次更新（global batch 4096、update_epoch 1）、critic 预热 0。
# 精度同 50k fp16 run：rollout 与计算 fp16，fp32 主权重，梯度缩放。
# 每 4 个 epoch 存一次并自动评测 Spatial（GPUS=0-3，fp16，base E0 5k，与训练同卡并行）。
#
# 提速（src/ddvla_ppo/train_speed.py，默认开；SPEED=0 关）：并行重建环境、结束后跳过、只训有效槽位。
# offload 默认保留（评测与训练同卡）；NO_OFFLOAD=1 关掉。
#
#   usage: [SPEED=0] [NO_OFFLOAD=1] bash scripts/launch/platform_5k_fp16_run.sh
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT
B5=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--5000_chkpt
[ -d $B5 ] || { echo "missing $B5" >&2; exit 1; }

if [ "${SPEED:-1}" = 1 ]; then
    export DDVLA_PARALLEL_RECONF=1 DDVLA_TRAIN_IDLE_SKIP=1 DDVLA_COMPACT_TRAIN=1
fi
EXTRA=()
[ "${NO_OFFLOAD:-0}" = 1 ] && EXTRA=(actor.enable_offload=False rollout.enable_offload=False)

unset DDVLA_TRAIN_GPUS   # 配置默认 0-7
EVERY=4 GPUS=0-3 SUITES=spatial PPO_LORA_RANK=0 PRECISION=fp16 BASE=$B5 \
exec bash scripts/launch/train_with_eval_fg.sh libero_spatial_ppo_ddvla \
    runner.max_epochs=96 runner.save_interval=4 \
    actor.model.model_path=$B5 \
    rollout.model.precision=fp16 actor.fsdp_config.mixed_precision.param_dtype=fp16 \
    actor.fsdp_config.mixed_precision.reduce_dtype=fp32 actor.fsdp_config.mixed_precision.buffer_dtype=fp16 \
    ++actor.fsdp_config.grad_scaler.enabled=True ++actor.fsdp_config.grad_scaler.init_scale=1024 \
    env.train.task_weights=null actor.optim.critic_warmup_steps=0 \
    actor.optim.lr=5e-7 actor.optim.adaptive_lr.enabled=True actor.optim.adaptive_lr.target=0.08 \
    actor.optim.adaptive_lr.max_lr=2.0e-6 actor.optim.adaptive_lr.lr_from_config_on_start=True \
    runner.logger.experiment_name=spatial_ddvla_e0-5k_fp16_96ep "${EXTRA[@]}"
