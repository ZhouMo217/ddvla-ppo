#!/bin/bash
# 一键启动 RLinf 训练（环境 B）。云平台任务与本机用同一个入口。
#
# 用法：bash scripts/launch/launch.sh <config 名，不带 .yaml> [hydra 覆盖参数...]
#   例：bash scripts/launch/launch.sh libero_spatial_ppo_ddvla_pilot
# 用哪些 GPU 由配置里的 cluster.component_placement 决定（物理编号，如 4-7）。
#
# 前提：共享盘挂在 /mnt/workspace/data/jiangxu；镜像已装 LIBERO 渲染所需系统库（或先跑 scripts/setup/install_sys_deps.sh）。
# 每次运行写到 runs/<config>-<时间>/：run.log、配置快照、git 版本。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
CONFIG=${1:?usage: launch.sh <config> [overrides...]}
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
export RLINF_EXT_MODULE=ddvla_ppo.rlinf_ext
export ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
# EGL aborts in mjr_readPixels on these hosts (docs/notes/backlog.md); render on CPU.
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS=${LP_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
# Models and LIBERO assets are on the shared disk; do not touch the network at run time.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONFAULTHANDLER=1
# Per-suite episode limits for joint training (ddvla_ppo.libero_suites); inert unless the env config sets
# max_episode_steps_by_suite. Faster resets as in evaluation (docs/notes/eval_speed.md); FAST_SCHED is eval-only.
export DDVLA_SUITE_LIMITS=1 DDVLA_FAST_SETTLE=${FAST_SETTLE:-1}

# Private Ray for this run (see src/ddvla_ppo/train_embodied.py): never attach to an evaluation's cluster, and on exit
# kill only the processes started from this temp dir (never `ray stop`). The socket path limit needs a short /tmp dir.
RAY_TMP=$(mktemp -d /tmp/raytr_XXXXXX)
export DDVLA_RAY_TMPDIR=$RAY_TMP
cleanup_ray() { pkill -TERM -f -- "$RAY_TMP" 2>/dev/null || true; sleep 3; pkill -9 -f -- "$RAY_TMP" 2>/dev/null || true; }
trap cleanup_ray EXIT
echo "private ray temp_dir=$RAY_TMP" | tee -a $RUN_DIR/versions.txt
cd $ROOT/RLinf
python -m ddvla_ppo.train_embodied \
    --config-path $ROOT/configs --config-name $CONFIG \
    runner.logger.log_path=$RUN_DIR "$@" 2>&1 | tee $RUN_DIR/run.log
exit ${PIPESTATUS[0]}
