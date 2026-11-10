#!/bin/bash
# 前台版 train_with_eval.sh，给平台任务用：训练在前台跑，eval_watch.sh 在后台定期评测；
# 训练结束后等评测把剩下的 checkpoint 评完再退出，退出码 = 训练的退出码。
# （train_with_eval.sh 会把两者都 nohup 到后台后立即返回，平台会以为任务已结束。）
#
#   usage: [EVERY=4 GPUS=0-3 BASE=<sft dir> SUITES=spatial PPO_LORA_RANK=0 PRECISION=fp16] \
#          bash scripts/launch/train_with_eval_fg.sh <config> [hydra 覆盖参数...]
#
# 评测相关环境变量见 eval_watch.sh；PRECISION 透传给 eval_libero.sh。
# 输出：训练日志 logs/train_<config>-<time>.log（同时打到 stdout），评测日志 <run_dir>/eval_watch.log。
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
CONFIG=${1:?usage: train_with_eval_fg.sh <config> [overrides...]}
cd $ROOT
unset CUDA_VISIBLE_DEVICES
export EVERY=${EVERY:-4} GPUS=${GPUS:-0-3} SUITES=${SUITES:-spatial} PPO_LORA_RANK=${PPO_LORA_RANK:-0}
[ -n "${BASE:-}" ] && export BASE
[ -n "${PRECISION:-}" ] && export PRECISION

before=$(ls -d runs/$CONFIG-* 2>/dev/null | sort | tail -1)
LOG=logs/train_$CONFIG-$(date +%Y%m%d-%H%M%S).log
# Process substitution (not a pipe) so $! is launch.sh itself and `wait` returns its exit code.
bash scripts/launch/launch.sh "$@" > >(tee $LOG) 2>&1 &
TRAIN_PID=$!

# launch.sh creates runs/<config>-<time> within seconds.
RUN_DIR=
for _ in $(seq 120); do
    RUN_DIR=$(ls -d runs/$CONFIG-* 2>/dev/null | sort | tail -1)
    [ -n "$RUN_DIR" ] && [ "$RUN_DIR" != "$before" ] && break
    RUN_DIR=
    sleep 1
done
if [ -n "$RUN_DIR" ]; then
    echo $RUN_DIR > logs/latest_run_dir.txt
    bash scripts/launch/eval_watch.sh $RUN_DIR > $RUN_DIR/eval_watch.log 2>&1 &
    WATCH_PID=$!
    echo "run dir $RUN_DIR, eval watcher pid $WATCH_PID (EVERY=$EVERY GPUS=$GPUS SUITES=$SUITES), log $RUN_DIR/eval_watch.log"
else
    echo "run dir did not appear; training without eval watcher" >&2
    WATCH_PID=
fi

wait $TRAIN_PID
RC=$?
echo "$(date '+%m-%d %H:%M') training exited with code $RC"
if [ -n "$WATCH_PID" ]; then
    echo "waiting for eval watcher to finish the remaining checkpoints"
    wait $WATCH_PID
    tail -n 40 $RUN_DIR/eval_watch.log
fi
exit $RC
