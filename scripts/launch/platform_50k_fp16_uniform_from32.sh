#!/bin/bash
# 平台任务入口（8 卡）：从 resume24 run 的 global_step_32（Spatial 单次评测 99.0%）续跑 24 个 epoch 到 56，
# 任务均匀采样（去掉 task 4 的 5 倍权重；env.train.task_weights 用配置默认 null = RLinf 原生均匀采样）。
# 其余与 resume24 一致：fp16 + grad scaler、自适应 lr（target 0.08，max 5e-6），起始 lr 7.5e-7（step 32 时的 lr）。
# 每 4 个 epoch 存一次并自动评测 Spatial（GPUS=0-3，fp16，base E0 50k，与训练同卡并行）。
#
# 提速（src/ddvla_ppo/train_speed.py，默认开；SPEED=0 关）：并行重建环境、结束后跳过、只训有效槽位。
# 3 卡 A/B（logs/bench_speed_*-1110-*）：每个 epoch 925 s -> 约 460 s，训练指标一致。
# offload 默认保留（评测与训练同卡，关掉显存可能不够）；NO_OFFLOAD=1 再省约 30 s/epoch。
#
#   usage: [SPEED=0] [NO_OFFLOAD=1] bash scripts/launch/platform_50k_fp16_uniform_from32.sh
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT
B50=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--50000_chkpt
RESUME=$ROOT/runs/libero_spatial_ppo_ddvla-20261110-124056/spatial_ddvla_e0-50k_fp16_taskw4x5_resume24/checkpoints/global_step_32
[ -f $RESUME/actor/model_state_dict/full_weights.pt ] || { echo "missing $RESUME" >&2; exit 1; }

if [ "${SPEED:-1}" = 1 ]; then
    export DDVLA_PARALLEL_RECONF=1 DDVLA_TRAIN_IDLE_SKIP=1 DDVLA_COMPACT_TRAIN=1
fi
EXTRA=()
[ "${NO_OFFLOAD:-0}" = 1 ] && EXTRA=(actor.enable_offload=False rollout.enable_offload=False)

unset DDVLA_TRAIN_GPUS   # 配置默认 0-7
EVERY=4 GPUS=0-3 SUITES=spatial PPO_LORA_RANK=0 PRECISION=fp16 BASE=$B50 \
exec bash scripts/launch/train_with_eval_fg.sh libero_spatial_ppo_ddvla \
    runner.max_epochs=56 runner.save_interval=4 runner.resume_dir=$RESUME \
    actor.model.model_path=$B50 \
    rollout.model.precision=fp16 actor.fsdp_config.mixed_precision.param_dtype=fp16 \
    actor.fsdp_config.mixed_precision.reduce_dtype=fp32 actor.fsdp_config.mixed_precision.buffer_dtype=fp16 \
    ++actor.fsdp_config.grad_scaler.enabled=True ++actor.fsdp_config.grad_scaler.init_scale=1024 \
    env.train.task_weights=null \
    actor.optim.lr=7.5e-7 actor.optim.adaptive_lr.enabled=True actor.optim.adaptive_lr.target=0.08 \
    actor.optim.adaptive_lr.max_lr=5.0e-6 actor.optim.adaptive_lr.lr_from_config_on_start=True \
    runner.logger.experiment_name=spatial_ddvla_e0-50k_fp16_uniform_from32 "${EXTRA[@]}"
