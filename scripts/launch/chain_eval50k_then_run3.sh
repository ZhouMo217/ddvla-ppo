#!/bin/bash
# 2026-11-09 用户决定的串联任务（GPU 4-7；0-3 由用户的占卡程序占着，不碰）：
#   1. 等 50k fp16 run（resume6，pid $TRAIN_PID）跑完 24 个 epoch；
#   2. Spatial 标准评测（fp16）：step 8/12/16/20/24 各一次，step 24 再加 rep2/rep3；
#   3. 从 run3（E0 5k 起点）global_step_48 续跑：fp16、均匀任务采样，其余与 run3 一致；
#   4. 续跑进程退出后，用 keeper_after_run.sh 把 4-7 交还给占卡程序。
# 如果第 1 步的 run 没跑到 step 24（中途崩溃），不评测也不续跑，直接把 4-7 交给占卡程序，等人工处理。
#   usage: nohup setsid bash scripts/launch/chain_eval50k_then_run3.sh <train_pid> > logs/chain_run3-<ts>.log 2>&1 &
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT
unset CUDA_VISIBLE_DEVICES
TRAIN_PID=${1:?usage: chain_eval50k_then_run3.sh <train_pid>}
GPUS=4-7
RUN50=runs/libero_spatial_ppo_ddvla-20261109-170349
CK50=$RUN50/spatial_ddvla_e0-50k_fp16_taskw4x5_resume6/checkpoints
B50=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--50000_chkpt
B5=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--5000_chkpt
RUN3_CK=$ROOT/runs/libero_spatial_ppo_ddvla-20261105-212143/spatial_ddvla_e0-5k_full_adaptive_run3/checkpoints/global_step_48
NAME=$(basename $RUN50)
log() { echo "$(date '+%m-%d %H:%M') $*"; }

log "waiting for 50k fp16 run (pid $TRAIN_PID) to exit"
while kill -0 $TRAIN_PID 2>/dev/null; do sleep 60; done
log "pid $TRAIN_PID exited"
if [ ! -f $CK50/global_step_24/actor/model_state_dict/full_weights.pt ]; then
    log "global_step_24 missing -> run did not finish; handing GPUs $GPUS to the keeper, no eval / no run3"
    exec bash scripts/maint/keeper_after_run.sh $TRAIN_PID 4,5,6,7
fi
sleep 120   # let Ray workers release GPU memory

evaluate() {  # <step> <run name>
    local f=$CK50/global_step_$1/actor/model_state_dict/full_weights.pt
    [ -f runs/eval/$2/summary.txt ] && { log "$2 already evaluated"; return; }
    log "evaluating $2"
    PRECISION=fp16 PPO_LORA_RANK=0 PPO_CKPT=$ROOT/$f GPUS=$GPUS RUN_NAME=$2 \
        bash scripts/launch/eval_libero.sh $B50 ddvla spatial < /dev/null > runs/eval/$2.log 2>&1
    if [ -f runs/eval/$2/summary.txt ]; then log "$2: $(head -2 runs/eval/$2/summary.txt | tr "\n" " ")"; else log "$2: FAILED, see runs/eval/$2.log"; fi
}
for s in 8 12 16 20 24; do evaluate $s $NAME-step$s; done
evaluate 24 $NAME-step24-rep2
evaluate 24 $NAME-step24-rep3

log "launching run3 continuation from global_step_48 (fp16, uniform tasks)"
TS=$(date +%m%d-%H%M)
before=$(ls -d runs/libero_spatial_ppo_ddvla-* | sort | tail -1)
DDVLA_TRAIN_GPUS=$GPUS DDVLA_KL_TRACE_DIR=$ROOT/runs/diag/kltrace-spatial-run3-from48-fp16-$TS nohup setsid bash scripts/launch/launch.sh libero_spatial_ppo_ddvla \
    runner.max_epochs=96 runner.save_interval=4 runner.resume_dir=$RUN3_CK actor.micro_batch_size=16 actor.model.model_path=$B5 \
    rollout.model.precision=fp16 actor.fsdp_config.mixed_precision.param_dtype=fp16 \
    actor.fsdp_config.mixed_precision.reduce_dtype=fp32 actor.fsdp_config.mixed_precision.buffer_dtype=fp16 \
    ++actor.fsdp_config.grad_scaler.enabled=True ++actor.fsdp_config.grad_scaler.init_scale=1024 \
    actor.optim.lr=3.33e-7 actor.optim.adaptive_lr.enabled=True actor.optim.adaptive_lr.target=0.08 \
    actor.optim.adaptive_lr.max_lr=2.0e-6 actor.optim.adaptive_lr.lr_from_config_on_start=True \
    runner.logger.experiment_name=spatial_ddvla_e0-5k_run3_from48_fp16 \
    > logs/train_libero_spatial_ppo_ddvla-run3from48-$TS.log 2>&1 < /dev/null &
sleep 60
RD=$(ls -d runs/libero_spatial_ppo_ddvla-* | sort | tail -1)
[ "$RD" != "$before" ] && echo $RD > logs/run3_from48_dir.txt
PID=$(ps -eo pid,args | grep "[p]ython -m ddvla_ppo.train_embodied" | awk '{print $1}' | head -1)
echo $PID > logs/run3_from48.pid
log "run3 continuation: dir $RD pid $PID log logs/train_libero_spatial_ppo_ddvla-run3from48-$TS.log"
[ -n "$PID" ] || PID=$TRAIN_PID   # launch failed: hand GPUs to the keeper right away
exec bash scripts/maint/keeper_after_run.sh $PID 4,5,6,7
