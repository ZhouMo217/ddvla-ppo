#!/bin/bash
# 环境 B：RLinf + openvla-oft + LIBERO（见方案 §4.3）。
# 系统包先由 install_sys_deps.sh 装好，这里用 --no-root 跳过 install.sh 内部的 sudo apt。
# 不能与 install_envC_openvla.sh 同时运行：两者都让 RLinf install.sh 原地修改并还原 RLinf/pyproject.toml。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
source $ROOT/scripts/net_env.sh
mkdir -p $ROOT/logs
cd $ROOT/RLinf
# install.sh 会复用 Python 版本相符的已有 venv；venv 内写死了绝对路径，
# 目录被移动过（activate 里记录的路径不是当前位置）或解释器不在共享盘上时先清掉重建
if [ -f .venv/bin/activate ] && { ! grep -qF "VIRTUAL_ENV='$PWD/.venv'" .venv/bin/activate \
        || [[ "$(readlink -f .venv/bin/python)" != $UV_PYTHON_INSTALL_DIR/* ]]; }; then
    uv venv .venv --python 3.11.14 --clear
fi
bash requirements/install.sh embodied --model openvla-oft --env libero --no-root "$@"
# 每个 venv 使用自己的 LIBERO 路径配置（放在共享盘，不用 ~/.libero）
grep -q LIBERO_CONFIG_PATH .venv/bin/activate || printf '\nexport LIBERO_CONFIG_PATH="$VIRTUAL_ENV/.libero"\n' >> .venv/bin/activate
source .venv/bin/activate
mkdir -p "$LIBERO_CONFIG_PATH"
echo n | python -c "import rlinf, torch; from libero.libero import benchmark; print(rlinf.__file__, torch.__version__, torch.cuda.is_available())"
ray --version
uv pip freeze > $ROOT/logs/envB_freeze.txt
