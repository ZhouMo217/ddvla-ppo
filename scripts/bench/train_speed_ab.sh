#!/bin/bash
# 训练提速 A/B：同一起点（50k fp16 run 的 global_step_32）、同样每卡负载（每卡 8 个环境、micro batch 8、每 rank 512 槽位
# 一个 mini-batch），各跑 2 个 epoch，不存 checkpoint、不评测，比较每个 epoch 各阶段用时和训练指标。
#   A = 现行设置；B = 关 actor/rollout offload（B_GC=1 时再关 gradient checkpointing，3 卡上 OOM） + 并行重建环境 + 结束后跳过 + 只训有效槽位
#   （后三项见 src/ddvla_ppo/train_speed.py）。
#
#   usage: GPUS=1-3 [ONLY=A|B] bash scripts/bench/train_speed_ab.sh
# 输出：logs/bench_speed_<A|B>-<时间>.log，run 目录在日志第一行附近（runs/libero_spatial_ppo_ddvla-*）。
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT
GPUS=${GPUS:?set GPUS, e.g. 1-3}
n=$(( ${GPUS#*-} - ${GPUS%-*} + 1 ))
B50=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--50000_chkpt
RESUME=$ROOT/runs/libero_spatial_ppo_ddvla-20261110-124056/spatial_ddvla_e0-50k_fp16_taskw4x5_resume24/checkpoints/global_step_32
TS=$(date +%m%d-%H%M)

COMMON=(
    runner.max_epochs=${MAX_EPOCHS:-34} runner.save_interval=-1 runner.resume_dir=$RESUME
    "runner.logger.logger_backends=[tensorboard]"
    env.train.total_num_envs=$((8 * n)) actor.micro_batch_size=8 actor.global_batch_size=$((512 * n))
    actor.model.model_path=$B50
    rollout.model.precision=fp16 actor.fsdp_config.mixed_precision.param_dtype=fp16
    actor.fsdp_config.mixed_precision.reduce_dtype=fp32 actor.fsdp_config.mixed_precision.buffer_dtype=fp16
    ++actor.fsdp_config.grad_scaler.enabled=True ++actor.fsdp_config.grad_scaler.init_scale=1024
    env.train.task_weights=null
    actor.optim.lr=7.5e-7 actor.optim.adaptive_lr.enabled=True actor.optim.adaptive_lr.target=0.08
    actor.optim.adaptive_lr.max_lr=5.0e-6 actor.optim.adaptive_lr.lr_from_config_on_start=True
)

run() {  # <A|B> <speed env vars, e.g. "DDVLA_COMPACT_TRAIN=1 ..."> [extra overrides...]
    local tag=$1 speed_env=$2; shift 2
    local log=logs/bench_speed_$tag-$TS.log
    echo "$(date '+%H:%M') start $tag -> $log"
    env $speed_env DDVLA_TRAIN_GPUS=$GPUS DDVLA_KL_TRACE_DIR=$ROOT/runs/diag/kltrace-bench-$tag-$TS \
        bash scripts/launch/launch.sh libero_spatial_ppo_ddvla "${COMMON[@]}" \
        runner.logger.experiment_name=bench_speed_$tag "$@" > $log 2>&1
    echo "$(date '+%H:%M') end $tag (exit $?)"
}

unset DDVLA_PARALLEL_RECONF DDVLA_TRAIN_IDLE_SKIP DDVLA_COMPACT_TRAIN
case ${ONLY:-BA} in *B*)
    run B "DDVLA_PARALLEL_RECONF=1 DDVLA_TRAIN_IDLE_SKIP=1 DDVLA_COMPACT_TRAIN=1" \
        ${B_GC:+actor.fsdp_config.gradient_checkpointing=False} actor.enable_offload=False rollout.enable_offload=False ;;
esac
case ${ONLY:-BA} in *A*) run A "" ;; esac
