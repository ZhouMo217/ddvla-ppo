#!/bin/bash
# 环境 A：DDVLA 官方参考环境（见方案 §4.3）。只装 Python 包，不改系统。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
source $ROOT/scripts/net_env.sh
mkdir -p $ROOT/logs
# venv 放在 DDVLA 仓库根目录的 .venv（已被其 .gitignore 忽略）
cd $ROOT/third_party/DiscreteDiffusionVLA
# 用 uv 管理的 Python 3.10（自带头文件）；系统 /usr/bin/python3.10 缺 Python.h，evdev 等编译会失败
uv venv .venv --python 3.10 --clear
source .venv/bin/activate
uv pip install -e .
# LIBERO 顶层 libero/ 没有 __init__.py，新式 editable 安装找不到它，需用 compat 模式
uv pip install -e ../LIBERO --config-settings editable_mode=compat
uv pip install -r experiments/robot/libero/libero_requirements.txt
# Python 3.10 下 tensorflow-metadata<=1.16 要求 protobuf<4.21，未固定时会解析到需要 protobuf>=5 的版本；
# protobuf 停在 3.20.x 后，wandb>=0.19 不再支持 protobuf 3，需固定 wandb<0.19（DDVLA finetune.py 会 import 它）；
# 实验日志实际用 swanlab，不固定版本会把 protobuf 升到 6.x、wrapt 升到 2.x，弄坏 TF 2.15，
# 与上面的约束一起解析时 uv 选到 swanlab 0.6.1
uv pip install numpy==1.26.0 packaging ninja "tensorflow-metadata==1.14.0" "wandb<0.19" "wrapt<1.15" swanlab
uv pip install "flash-attn==2.5.5" --no-build-isolation
# 每个 venv 使用自己的 LIBERO 路径配置（放在共享盘，不用 ~/.libero）
grep -q LIBERO_CONFIG_PATH .venv/bin/activate || printf '\nexport LIBERO_CONFIG_PATH="$VIRTUAL_ENV/.libero"\n' >> .venv/bin/activate
source .venv/bin/activate
mkdir -p "$LIBERO_CONFIG_PATH"
cd /tmp
echo n | python -c "import torch, transformers, flash_attn, libero, prismatic; from libero.libero import benchmark; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, flash_attn.__version__)"
uv pip freeze > $ROOT/logs/envA_freeze.txt
