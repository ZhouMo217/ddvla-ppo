#!/bin/bash
# E0 解码评测矩阵（docs/notes/eval_matrix_e0.md）：同一个 E0 checkpoint，扫 K、采样词表、贪心。
# 两条队列并行：队列 a 用 GPU 0-3，队列 b 用 GPU 4-7，各自依次跑；每组 4 个 suite × 500 episode。
#
#   usage: bash scripts/launch/eval_matrix_e0.sh <checkpoint_dir> [a|b|both] [group ...]
#     默认 both、全部组；指定 group 时只跑这些组（仍按所属队列分配 GPU）。
#
# 组定义：名字 队列 K 词表 TEMP CHOICE_TEMP
#   TEMP<=0 为贪心取 token；CHOICE_TEMP 是位置选择的 Gumbel 噪声（0 = 确定性）。
# DRY_RUN=1 只打印每组参数。
# 结果：runs/eval/E0-matrix-<组名>-<时间>/summary.txt；队列日志 logs/eval_matrix_e0_<队列>.log
set -e
CKPT=$(realpath ${1:?usage: eval_matrix_e0.sh <checkpoint_dir> [a|b|both] [group ...]})
LANES=${2:-both}
shift $(( $# >= 2 ? 2 : $# ))
ONLY=" $* "
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo

# 优先级：P1 定词表并复现官方 → P2 画 K 曲线 → P3 贪心参照
GROUPS_DEF="
g0-K2-bins-rep  b 2  bins 1.0 1.0
g1-K2-full      a 2  full 1.0 1.0
g2-K12-full     a 12 full 1.0 1.0
g6-K12-bins     b 12 bins 1.0 1.0
g3-K1-bins      b 1  bins 1.0 1.0
g4-K4-bins      b 4  bins 1.0 1.0
g5-K8-bins      a 8  bins 1.0 1.0
g7-K1-greedy    a 1  bins -1  1.0
g8-K2-greedy    b 2  bins -1  0.0
"

run_lane() {
    local lane=$1 gpus=$2
    echo "$GROUPS_DEF" | while read name l k vocab temp ctemp; do
        [ -z "$name" ] || [ "$l" != "$lane" ] && continue
        [ "$ONLY" != "  " ] && [[ "$ONLY" != *" $name "* ]] && continue
        echo "=== $(date '+%m-%d %H:%M') lane $lane: $name (K=$k vocab=$vocab temp=$temp choice_temp=$ctemp)"
        if [ -n "$DRY_RUN" ]; then
            echo "    GPUS=$gpus NUM_STEPS=$k VOCAB=$vocab TEMP=$temp CHOICE_TEMP=$ctemp eval_libero.sh $CKPT ddvla"
            continue
        fi
        GPUS=$gpus NUM_STEPS=$k VOCAB=$vocab TEMP=$temp CHOICE_TEMP=$ctemp \
            RUN_NAME=E0-matrix-$name-$(date +%Y%m%d-%H%M%S) \
            bash $ROOT/scripts/launch/eval_libero.sh $CKPT ddvla < /dev/null || echo "!!! $name failed"
    done
    echo "=== $(date '+%m-%d %H:%M') lane $lane done"
}

unset CUDA_VISIBLE_DEVICES
case $LANES in
    a) run_lane a 0-3 ;;
    b) run_lane b 4-7 ;;
    both)
        run_lane a 0-3 > $ROOT/logs/eval_matrix_e0_a.log 2>&1 &
        sleep 60   # stagger model loading
        run_lane b 4-7 > $ROOT/logs/eval_matrix_e0_b.log 2>&1 &
        wait ;;
    *) echo "unknown lane $LANES (expected a, b or both)" >&2; exit 1 ;;
esac
