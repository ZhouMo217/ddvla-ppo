#!/bin/bash
# 环境 C：原生 OpenVLA + LIBERO（见方案 §4.3），服务 E-1。
# 不能与 install_envB_rlinf.sh 同时运行：两者都让 RLinf install.sh 原地修改并还原 RLinf/pyproject.toml。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
source $ROOT/scripts/net_env.sh
mkdir -p $ROOT/logs
cd $ROOT/RLinf
# 同 install_envB_rlinf.sh：目录移动过的旧 venv 先清掉重建
if [ -f .venv-openvla/bin/activate ] && ! grep -qF "VIRTUAL_ENV='$PWD/.venv-openvla'" .venv-openvla/bin/activate; then
    uv venv .venv-openvla --python 3.11.14 --clear
fi
bash requirements/install.sh embodied --model openvla --env libero --venv .venv-openvla --no-root "$@"
# 每个 venv 使用自己的 LIBERO 路径配置（放在共享盘，不用 ~/.libero）
grep -q LIBERO_CONFIG_PATH .venv-openvla/bin/activate || printf '\nexport LIBERO_CONFIG_PATH="$VIRTUAL_ENV/.libero"\n' >> .venv-openvla/bin/activate
source .venv-openvla/bin/activate
mkdir -p "$LIBERO_CONFIG_PATH"
echo n | python -c "import rlinf, torch, prismatic; from libero.libero import benchmark; print(rlinf.__file__, torch.__version__, prismatic.__file__)"
uv pip freeze > $ROOT/logs/envC_freeze.txt
