#!/bin/bash
# 一条命令起 PPO 训练和定期评测：launch.sh 在后台训练，eval_watch.sh 盯它的目录，每 EVERY 步评一次。
# 两者都 nohup，关掉终端或会话也会继续。
#
#   usage: bash scripts/launch/train_with_eval.sh <config> [hydra 覆盖参数...]
#     例：EVERY=20 bash scripts/launch/train_with_eval.sh libero10_ppo_ddvla runner.max_epochs=100 runner.save_interval=20
#
#   save_interval 要能被 EVERY 整除对上，否则有的 checkpoint 不会被评。
# 输出：训练日志 logs/<run 名>.log，评测日志 <run_dir>/eval_watch.log；run 目录写在 logs/latest_run_dir.txt。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
CONFIG=${1:?usage: train_with_eval.sh <config> [overrides...]}
cd $ROOT
unset CUDA_VISIBLE_DEVICES
before=$(ls -d runs/$CONFIG-* 2>/dev/null | sort | tail -1)

nohup bash scripts/launch/launch.sh "$@" > logs/train_$CONFIG-$(date +%Y%m%d-%H%M%S).log 2>&1 &
TRAIN_PID=$!

# launch.sh creates runs/<config>-<time> within seconds.
for _ in $(seq 60); do
    RUN_DIR=$(ls -d runs/$CONFIG-* 2>/dev/null | sort | tail -1)
    [ -n "$RUN_DIR" ] && [ "$RUN_DIR" != "$before" ] && break
    sleep 1
done
[ -n "$RUN_DIR" ] && [ "$RUN_DIR" != "$before" ] || { echo "run dir did not appear; training pid $TRAIN_PID" >&2; exit 1; }
echo $RUN_DIR > logs/latest_run_dir.txt

nohup bash scripts/launch/eval_watch.sh $RUN_DIR > $RUN_DIR/eval_watch.log 2>&1 &
echo "training pid $TRAIN_PID, run dir $RUN_DIR"
echo "eval watcher pid $!, log $RUN_DIR/eval_watch.log"
