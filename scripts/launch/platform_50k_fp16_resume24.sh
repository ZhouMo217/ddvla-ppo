#!/bin/bash
# 平台任务入口（8 卡）：50k fp16 run（resume6，跑到 epoch 24）续跑到 epoch 48，每 4 个 epoch 存一次并评测 Spatial。
# 设置与 resume6 一致：fp16 + grad scaler、task 4 权重 5 倍、自适应 lr（target 0.08，max 5e-6），
# 起始 lr 7.5e-7 = resume6 最后一个 epoch 的 next_lr。8 卡时 micro_batch_size 用配置默认值 8（= 64 envs / 8）。
# 评测与训练同卡并行（GPUS=0-3，fp16，base E0 50k）；run3 时同样做法单卡峰值约 101 GB（H200 141 GB 够用），
# 主机内存峰值约 964 GB。
#
#   usage: bash scripts/launch/platform_50k_fp16_resume24.sh
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT
B50=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--50000_chkpt
RESUME=$ROOT/runs/libero_spatial_ppo_ddvla-20261109-170349/spatial_ddvla_e0-50k_fp16_taskw4x5_resume6/checkpoints/global_step_24
[ -f $RESUME/actor/model_state_dict/full_weights.pt ] || { echo "missing $RESUME" >&2; exit 1; }

unset DDVLA_TRAIN_GPUS   # 配置默认 0-7
EVERY=4 GPUS=0-3 SUITES=spatial PPO_LORA_RANK=0 PRECISION=fp16 BASE=$B50 \
exec bash scripts/launch/train_with_eval_fg.sh libero_spatial_ppo_ddvla \
    runner.max_epochs=48 runner.save_interval=4 runner.resume_dir=$RESUME \
    actor.model.model_path=$B50 \
    rollout.model.precision=fp16 actor.fsdp_config.mixed_precision.param_dtype=fp16 \
    actor.fsdp_config.mixed_precision.reduce_dtype=fp32 actor.fsdp_config.mixed_precision.buffer_dtype=fp16 \
    ++actor.fsdp_config.grad_scaler.enabled=True ++actor.fsdp_config.grad_scaler.init_scale=1024 \
    'env.train.task_weights=[1,1,1,1,5,1,1,1,1,1]' \
    actor.optim.lr=7.5e-7 actor.optim.adaptive_lr.enabled=True actor.optim.adaptive_lr.target=0.08 \
    actor.optim.adaptive_lr.max_lr=5.0e-6 actor.optim.adaptive_lr.lr_from_config_on_start=True \
    runner.logger.experiment_name=spatial_ddvla_e0-50k_fp16_taskw4x5_resume24
