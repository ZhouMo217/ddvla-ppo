#!/bin/bash
# 一键启动 flow 线的 RLinf 训练（环境 B）：OpenVLA 主干 + GR00T flow 头 + ReinFlow PPO。
#
# 用法：bash scripts/launch/launch_flow.sh <config 名，不带 .yaml> [hydra 覆盖参数...]
#   例：bash scripts/launch/launch_flow.sh libero_spatial_ppo_openvla_flow actor.model.model_path=<SFT ckpt>
# 用哪些 GPU 由配置里的 cluster.component_placement 决定（物理编号，如 4-7；FLOW_TRAIN_GPUS 覆盖）。
#
# 与 launch.sh 相同，只换三处：注册 openvla_flow（python -m openvla_flow.train_embodied +
# RLINF_EXT_MODULE）、配置目录、SwanLab 由配置决定（正式 ddvla-ppo / 冒烟 ddvla-ppo-debug 用覆盖）。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
CONFIG=${1:?usage: launch_flow.sh <config> [overrides...]}
shift
if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
    echo "CUDA_VISIBLE_DEVICES is ignored by RLinf (it enumerates all GPUs and sets it per worker);" >&2
    echo "choose GPUs with cluster.component_placement in the config instead, and unset CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
source $ROOT/scripts/net_env.sh
source $ROOT/RLinf/.venv/bin/activate

nvidia-smi --query-gpu=index,name,memory.used,driver_version --format=csv,noheader
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "$DRIVER" -ge 570 ] || { echo "expected NVIDIA driver >= 570, found $DRIVER" >&2; exit 1; }

RUN_DIR=$ROOT/runs/$CONFIG-$(date +%Y%m%d-%H%M%S)
mkdir -p $RUN_DIR
{
    echo "ddvla-ppo $(git -C $ROOT rev-parse HEAD)$(git -C $ROOT diff --quiet || echo ' (dirty)')"
    echo "RLinf     $(git -C $ROOT/RLinf rev-parse HEAD)"
    echo "overrides: $*"
} > $RUN_DIR/versions.txt
cp $ROOT/configs/$CONFIG.yaml $RUN_DIR/

export EMBODIED_PATH=$ROOT/RLinf/examples/embodiment
export PYTHONPATH=$ROOT/src:$ROOT/RLinf:$PYTHONPATH
export RLINF_EXT_MODULE=openvla_flow.rlinf_ext
export ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
# EGL aborts in mjr_readPixels on these hosts (docs/notes/backlog.md); render on CPU.
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS=${LP_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONFAULTHANDLER=1
# Generic patches from the DDVLA line, registered by openvla_flow.rlinf_ext (per-suite limits, fast settle).
export DDVLA_SUITE_LIMITS=1 DDVLA_FAST_SETTLE=${FAST_SETTLE:-1}

# Private Ray for this run: never attach to an evaluation's cluster, and on exit kill only the processes
# started from this temp dir (never `ray stop`). The socket path limit needs a short /tmp dir.
RAY_TMP=$(mktemp -d /tmp/raytr_XXXXXX)
export DDVLA_RAY_TMPDIR=$RAY_TMP
cleanup_ray() { pkill -TERM -f -- "$RAY_TMP" 2>/dev/null || true; sleep 3; pkill -9 -f -- "$RAY_TMP" 2>/dev/null || true; }
trap cleanup_ray EXIT
echo "private ray temp_dir=$RAY_TMP" | tee -a $RUN_DIR/versions.txt
cd $ROOT/RLinf
python -m openvla_flow.train_embodied \
    --config-path $ROOT/configs --config-name $CONFIG \
    runner.logger.log_path=$RUN_DIR "$@" 2>&1 | tee $RUN_DIR/run.log
exit ${PIPESTATUS[0]}
