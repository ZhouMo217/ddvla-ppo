#!/bin/bash
# 下载项目所需的模型与数据到共享盘（见方案 §4.3）。可重复执行，已下载的文件会跳过。
set -e
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
source $ROOT/scripts/net_env.sh
source $ROOT/RLinf/.venv/bin/activate
M=$ROOT/models
D=$ROOT/data

# OpenVLA 7B 基础权重：E-1（原生 OpenVLA SFT）与 E0（DDVLA SFT）的共同起点
hf download openvla/openvla-7b --local-dir $M/openvla-7b
# 官方原生 OpenVLA 在 LIBERO-Spatial 上的 SFT 权重：E-1 可复用的候选，需核对数据来历
hf download openvla/openvla-7b-finetuned-libero-spatial --local-dir $M/openvla-7b-finetuned-libero-spatial
# RLinf 文档使用的 OpenVLA-OFT Spatial SFT 权重：环境 B 中官方 GRPO 配置的冒烟起点
hf download Haozhan72/Openvla-oft-SFT-libero-spatial-traj1 --local-dir $M/Openvla-oft-SFT-libero-spatial-traj1
# LIBERO 四个 suite 的演示数据（RLDS 格式）：两条 SFT 分支共用
hf download openvla/modified_libero_rlds --repo-type dataset --local-dir $D/modified_libero_rlds

du -sh $M/* $D/*
