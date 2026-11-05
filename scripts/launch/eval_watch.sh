#!/bin/bash
# 盯一个 PPO 训练目录，每出一个 global_step 为 EVERY 倍数的 checkpoint，就用 eval_libero.sh 评一次（默认四个 suite）。
# 评测依次进行（一次一个），用自己的私有 Ray，可以与训练同机并行。
#
#   usage: bash scripts/launch/eval_watch.sh <run_dir>
#     run_dir   launch.sh 建的目录，如 runs/libero10_ppo_ddvla-20261105-1520
#
# 环境变量：
#   EVERY=20     评哪些 step（global_step % EVERY == 0）
#   GPUS=0-7     评测用的 GPU（与训练共用也可以，评测只占几十 GB）
#   BASE=<E0 50k>  SFT 起点目录（PPO 权重按训练时的 LoRA/value head 结构载入其上）
#   SUITES="spatial object goal 10"  评哪些 suite
#   PPO_LORA_RANK=32  训练时的 LoRA rank，全参数训练设 0（传给 eval_libero.sh）
#
# 训练进程（以 runner.logger.log_path=<run_dir> 识别）退出、且所有 checkpoint 都评完后，脚本自行退出。
# 结果：runs/eval/<run_dir 名>-step<N>/summary.txt；日志 <run_dir>/eval_watch.log。已有 summary 的 step 会跳过。
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
RUN_DIR=$(realpath ${1:?usage: eval_watch.sh <run_dir>})
EVERY=${EVERY:-20}
BASE=${BASE:-$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--50000_chkpt}
SUITES=${SUITES:-spatial object goal 10}
NAME=$(basename $RUN_DIR)
cd $ROOT
unset CUDA_VISIBLE_DEVICES

training_alive() { pgrep -f -- "runner.logger.log_path=$RUN_DIR" > /dev/null; }

# Echo "<step> <full_weights.pt>" for checkpoints that are due and not yet evaluated, oldest first.
pending() {
    find $RUN_DIR -path '*/checkpoints/global_step_*/actor/model_state_dict/full_weights.pt' 2>/dev/null |
    while read f; do
        s=$(echo $f | sed 's#.*/global_step_\([0-9]*\)/.*#\1#')
        [ $((s % EVERY)) -eq 0 ] || continue
        [ -f runs/eval/$NAME-step$s/summary.txt ] && continue
        echo "$s $f"
    done | sort -n
}

echo "$(date '+%m-%d %H:%M') watching $RUN_DIR every $EVERY steps, base $BASE, suites $SUITES, lora rank ${PPO_LORA_RANK:-32}"
while true; do
    next=$(pending | head -1)
    if [ -z "$next" ]; then
        training_alive || { echo "$(date '+%m-%d %H:%M') training finished and nothing left to evaluate"; exit 0; }
        sleep 60
        continue
    fi
    read s f <<< "$next"
    # Wait until rank 0 has finished writing the 15 GB file.
    s1=-1; s2=$(stat -c %s $f)
    while [ "$s1" != "$s2" ]; do sleep 60; s1=$s2; s2=$(stat -c %s $f); done
    echo "$(date '+%m-%d %H:%M') step $s: evaluating $f"
    PPO_CKPT=$f GPUS=${GPUS:-0-7} RUN_NAME=$NAME-step$s \
        bash $ROOT/scripts/launch/eval_libero.sh $BASE ddvla $SUITES < /dev/null > runs/eval/$NAME-step$s.log 2>&1
    if [ -f runs/eval/$NAME-step$s/summary.txt ]; then
        echo "$(date '+%m-%d %H:%M') step $s: $(grep 'mean over suites' runs/eval/$NAME-step$s/summary.txt)"
        grep -v 'per task' runs/eval/$NAME-step$s/summary.txt | sed 's/^/    /'
    else
        echo "$(date '+%m-%d %H:%M') step $s: evaluation FAILED, see runs/eval/$NAME-step$s.log; not retried"
        mkdir -p runs/eval/$NAME-step$s && echo "failed, see ../$NAME-step$s.log" > runs/eval/$NAME-step$s/summary.txt
    fi
done
