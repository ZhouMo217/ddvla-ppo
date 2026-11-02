#!/bin/bash
# GPU 冒烟：环境 B 跑 RLinf 官方 OpenVLA-OFT GRPO（LIBERO-Spatial）的短程版本。
# 只验证 RLinf + 渲染 + Ray + FSDP 端到端能跑通，不看效果；不存 checkpoint、不录视频。
# 用法：bash smoke_rlinf_oft_grpo.sh [max_epochs] [hydra 覆盖参数...]
#   例：bash smoke_rlinf_oft_grpo.sh 1 algorithm.recompute_logprobs=True   # 测 rollout/训练两端 log-prob 差
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
source $ROOT/scripts/net_env.sh
source $ROOT/RLinf/.venv/bin/activate
cd $ROOT/RLinf
MODEL=$ROOT/models/Openvla-oft-SFT-libero-spatial-traj1
EPOCHS=${1:-2}
shift || true
LOG_DIR=$ROOT/runs/smoke_oft_grpo_$(date +%Y%m%d-%H%M%S)
mkdir -p $LOG_DIR

export EMBODIED_PATH=$ROOT/RLinf/examples/embodiment
# 渲染后端：本机 EGL 会在 glReadPixels 处间歇性 abort（见 docs/notes/backlog.md），默认用 CPU 渲染。
# OSMesa 走 llvmpipe，默认每个上下文按核数开线程；64 个环境并发时限制线程数避免超额订阅。
RENDER=${RENDER:-osmesa}
export MUJOCO_GL=$RENDER PYOPENGL_PLATFORM=$RENDER ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
[ "$RENDER" = osmesa ] && export LP_NUM_THREADS=${LP_NUM_THREADS:-2}
export PYTHONPATH=$ROOT/RLinf:$PYTHONPATH
# env 子进程若因原生代码（MuJoCo/EGL）崩溃不会留下 Python traceback；打开 faulthandler 打印 C 栈
export PYTHONFAULTHANDLER=1

# 权重目录带 trust_remote_code 的 *_prismatic.py。16 个 worker 同时首次加载时会并发往
# HF_HOME/modules 写这些文件，其中一个读到半截文件就报 "has no attribute 'OpenVLAConfig'"。
# 先在单进程里加载一次，把 remote code 缓存写完整。
python -c "
import sys
from transformers import AutoConfig, AutoProcessor
AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)
AutoProcessor.from_pretrained(sys.argv[1], trust_remote_code=True)
" $MODEL

# save_interval=-1：冒烟不保存 checkpoint（RLinf 只要 save_interval>0 就会在最后一步存一份约 57G 的完整权重与优化器状态）
# 64 个并行环境 × 512 步 / chunk 8 = 4096 个决策样本；global batch 1024 可整除
python examples/embodiment/train_embodied_agent.py \
    --config-path $EMBODIED_PATH/config --config-name libero_spatial_grpo_openvlaoft \
    runner.logger.log_path=$LOG_DIR \
    runner.max_epochs=$EPOCHS runner.save_interval=-1 runner.val_check_interval=-1 \
    env.train.rollout_epoch=1 env.train.total_num_envs=64 \
    env.train.video_cfg.save_video=False env.eval.total_num_envs=8 env.eval.video_cfg.save_video=False \
    actor.global_batch_size=1024 actor.micro_batch_size=32 \
    rollout.model.model_path=$MODEL actor.model.model_path=$MODEL "$@" \
    2>&1 | tee $LOG_DIR/run.log
