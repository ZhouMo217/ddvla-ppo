#!/bin/bash
# 在 LIBERO-Spatial 上评 E0（DDVLA SFT）各个 checkpoint，用来挑 RL 的弱起点。
# 两条队列并行：GPU 0-3 评 5k/15k/25k/35k/45k，GPU 4-7 评 10k/20k/30k/40k/50k。
#
#   usage: bash scripts/launch/sweep_e0_spatial.sh
#
# 结果：runs/eval/E0-sweep-spatial-<step>/summary.txt；队列日志 logs/sweep_e0_spatial_{a,b}.log；
# 全部结束后汇总到 logs/sweep_e0_spatial_summary.txt。已有 summary 的 step 跳过。
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
RUN=E0-ddvla-libero4-20261103-1435
cd $ROOT
unset CUDA_VISIBLE_DEVICES

# Load each checkpoint's remote code once, serially. Otherwise the many workers of an eval write
# transformers_modules/<ckpt>/ at the same time and some read a half-written processing_prismatic.py
# (10k/20k failed this way on 2026-11-05 with "no attribute PrismaticImageProcessor").
for k in 5 10 15 20 25 30 35 40 45 50; do
    RLinf/.venv/bin/python -c "import sys; from transformers import AutoConfig, AutoProcessor; AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True); AutoProcessor.from_pretrained(sys.argv[1], trust_remote_code=True)" \
        runs/sft/$RUN/$RUN--${k}000_chkpt > /dev/null 2>&1 || echo "prewarm ${k}k failed"
done

lane() {
    local gpus=$1; shift
    for k in "$@"; do
        local step=${k}000
        local name=E0-sweep-spatial-${k}k
        [ -f runs/eval/$name/summary.txt ] && continue
        echo "=== $(date '+%m-%d %H:%M') step $step on GPUs $gpus"
        GPUS=$gpus RUN_NAME=$name bash scripts/launch/eval_libero.sh runs/sft/$RUN/$RUN--${step}_chkpt ddvla spatial < /dev/null \
            || echo "!!! step $step failed"
    done
    echo "=== $(date '+%m-%d %H:%M') lane $gpus done"
}

lane 0-3 5 15 25 35 45 > logs/sweep_e0_spatial_a.log 2>&1 &
sleep 60  # stagger model loading
lane 4-7 10 20 30 40 50 > logs/sweep_e0_spatial_b.log 2>&1 &
wait

{
    echo "E0 SFT checkpoints on LIBERO-Spatial (500 episodes each, K=2, T=1.0)"
    for k in 5 10 15 20 25 30 35 40 45 50; do
        f=runs/eval/E0-sweep-spatial-${k}k/summary.txt
        printf "%3sk  %s\n" $k "$( [ -f $f ] && grep -m1 libero_spatial $f || echo missing)"
    done
} | tee logs/sweep_e0_spatial_summary.txt
