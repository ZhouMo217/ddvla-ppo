#!/bin/bash
# 临时让出 GPU 1-3 做一次评测：停掉 1-7 的占卡 → 在 4-7 重启占卡 → 在 1-3 评 E0 5k（Spatial，fp16）→ 恢复 1-7 占卡。
# 占卡程序是用户的 /mnt/workspace/gpu_keep.py（deepspeed 一组进程），日志 /mnt/workspace/gpu_keep.log。
#
#   usage: nohup setsid bash scripts/maint/eval_5k_fp16_with_keeper.sh <keeper launcher pid> > logs/<name>.log 2>&1 &
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
KEEPER_PID=${1:?keeper deepspeed launcher pid}
B5=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--5000_chkpt
NAME=E0-5k-spatial-fp16
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

start_keeper() {  # <comma-separated gpu ids>
    (cd /mnt/workspace && nohup setsid /usr/local/bin/deepspeed --include localhost:$1 gpu_keep.py >> /mnt/workspace/gpu_keep.log 2>&1 < /dev/null &)
    sleep 5
    pgrep -f -- "/usr/local/bin/deepspeed --include localhost:$1 gpu_keep.py" | head -1
}
stop_keeper() {  # <launcher pid>
    local pids="$1 $(pgrep -P $1) $(for c in $(pgrep -P $1); do pgrep -P $c; done)"
    kill -TERM $pids 2>/dev/null
    for _ in $(seq 60); do ps -p $1 > /dev/null || break; sleep 1; done
    kill -9 $pids 2>/dev/null
    sleep 10
}

log "stopping keeper $KEEPER_PID (GPUs 1-7)"
stop_keeper $KEEPER_PID
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
K47=$(start_keeper 4,5,6,7)
log "keeper on 4-7: launcher pid $K47"

log "evaluating $NAME on GPUs 1-3"
cd $ROOT
PRECISION=fp16 GPUS=1-3 RUN_NAME=$NAME bash scripts/launch/eval_libero.sh $B5 ddvla spatial < /dev/null > runs/eval/$NAME.log 2>&1
if [ -f runs/eval/$NAME/summary.txt ]; then log "result: $(head -2 runs/eval/$NAME/summary.txt | tr '\n' ' ')"; else log "eval FAILED, see runs/eval/$NAME.log"; fi

sleep 30
log "restoring keeper on 1-7"
stop_keeper $K47
K17=$(start_keeper 1,2,3,4,5,6,7)
log "keeper on 1-7: launcher pid $K17"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
