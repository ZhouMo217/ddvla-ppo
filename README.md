# ddvla-ppo：OpenVLA 系离散扩散 VLA 的 PPO 后训练

在 DDVLA（OpenVLA 系离散扩散 VLA）上，参照 dVLA-RL 实现去噪路径 PPO，接入 RLinf，在 LIBERO 四个 suite 上验证。方案、实验矩阵与验收标准见 `docs/OpenVLA离散扩散-PPO项目规划与实验方案.md`（下称“方案”）。

## 目录

```
ddvla-ppo/                      # 本仓库（git）
├── README.md                   # 本文件：目录索引与环境使用说明
├── docs/
│   ├── OpenVLA离散扩散-PPO项目规划与实验方案.md
│   └── notes/                  # ddvla_decoding_notes.md（解码代码阅读）、backlog.md（待办备忘录）、roadmap.md（路线与决策记录，先读这个）、smoke_diag_records.md（冒烟与诊断结论，产物已删）、spatial_ppo_lessons.md（Spatial 全量 PPO 经验报告）
├── src/ddvla_ppo/              # 本项目模型适配器、解码、目标函数；经 RLINF_EXT_MODULE 注册进 RLinf
├── configs/                    # 本项目 Hydra 配置（pilot、E0/E1/E2），继承 RLinf 的 env/model 默认配置
├── scripts/
│   ├── net_env.sh              # 代理、PyPI 镜像、uv/HF 缓存路径；所有脚本先 source 它
│   ├── setup/                  # 环境安装、系统库、模型与数据下载
│   ├── smoke/                  # 冒烟测试
│   ├── bench/                  # 性能基准（CPU 渲染吞吐）
│   ├── diag/                   # 一次性诊断（权重同步比对、bf16 batch 一致性）
│   └── launch/                 # 训练/评测一键入口
│       ├── launch.sh           #   RLinf PPO（环境 B）：bash scripts/launch/launch.sh <config> [覆盖]
│       ├── sft_libero4.sh      #   E-1/E0 四 suite SFT（环境 A）：bash scripts/launch/sft_libero4.sh <ddvla|oft_discrete>
│       └── sft_finetune_entry.py  # SFT 入口：包装 DDVLA finetune.py（余弦开关、SwanLab、E-1 修补）
│
│   以下不进本仓库 git（见 .gitignore）：
├── RLinf/                      # 上游仓库（独立 git，固定 revision 见方案 §17）；环境 B .venv、环境 C .venv-openvla
├── third_party/
│   ├── DiscreteDiffusionVLA/   # 上游仓库（libero 分支）；环境 A .venv
│   └── LIBERO/                 # 上游仓库，仅环境 A 使用
├── models/  data/              # 权重与演示数据（scripts/setup/download_assets.sh）
├── logs/                       # 安装与下载日志、依赖清单 env{A,B,C}_freeze.txt
└── runs/<名字>-<时间>/          # 每次训练/冒烟的输出（日志、checkpoint、配置快照）
```

uv、Python 解释器、uv/HF 缓存放在用户目录 `/mnt/workspace/data/jiangxu/` 的隐藏目录里，与其他项目共用；三个 venv 的划分原因见方案 §4.3。

## 每次开新终端

```bash
source /mnt/workspace/data/jiangxu/ddvla-ppo/scripts/net_env.sh   # 代理、京东 PyPI 镜像、uv/HF 缓存路径
```

然后按用途激活一个环境（同一时刻只激活一个；切换时直接 source 另一个即可）：

| 环境 | 激活命令 | 工作目录 | 用来做什么 |
|---|---|---|---|
| A：DDVLA 官方参考 | `source /mnt/workspace/data/jiangxu/ddvla-ppo/third_party/DiscreteDiffusionVLA/.venv/bin/activate` | `third_party/DiscreteDiffusionVLA` | DDVLA SFT（E0）、官方 LIBERO 评测，作为输出与 log-prob 对齐基准 |
| B：RLinf + DDVLA | `source /mnt/workspace/data/jiangxu/ddvla-ppo/RLinf/.venv/bin/activate` | `RLinf` | 模型适配、rollout/重算、PPO（E1/E2）；官方 OpenVLA-OFT 冒烟 |
| C：原生 OpenVLA | `source /mnt/workspace/data/jiangxu/ddvla-ppo/RLinf/.venv-openvla/bin/activate` | `RLinf` | 原生 OpenVLA SFT 与评测（E-1） |

## 常用命令

```bash
# A：DDVLA 官方 LIBERO-Spatial 评测（参数见 LIBERO.md 与 scripts/eval_libero_object_batch.sh）
cd /mnt/workspace/data/jiangxu/ddvla-ppo/third_party/DiscreteDiffusionVLA
python experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint <ckpt> --task_suite_name libero_spatial --center_crop True ...

# A：DDVLA SFT（参照 finetune.sh，把 dataset_name 换成 libero_spatial_no_noops）
torchrun --standalone --nnodes 1 --nproc-per-node <N> vla-scripts/finetune.py \
    --vla_path /mnt/workspace/data/jiangxu/ddvla-ppo/models/openvla-7b \
    --data_root_dir /mnt/workspace/data/jiangxu/ddvla-ppo/data/modified_libero_rlds \
    --dataset_name libero_spatial_no_noops --use_discrete_diffusion True ...

# B：官方 OpenVLA-OFT GRPO 短程冒烟（2 轮，输出到 runs/smoke_oft_grpo_<时间>/）
bash /mnt/workspace/data/jiangxu/ddvla-ppo/scripts/smoke/smoke_rlinf_oft_grpo.sh 2

# 任意环境：CPU 渲染的 LIBERO 冒烟，不占 GPU
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python /mnt/workspace/data/jiangxu/ddvla-ppo/scripts/smoke/libero_sim_smoke.py
```

有 GPU 时渲染用 `MUJOCO_GL=egl`；RLinf 跑训练前先 `ray status`，`ray stop` 会停掉整机的 Ray。

## 实验日志：SwanLab

不用 wandb。RLinf 配置里用 `runner.logger.logger_backends: ["tensorboard", "swanlab"]`；DDVLA 等直接调用 wandb 的脚本，在入口处用 `sys.modules["wandb"] = swanlab`（即 `import swanlab as wandb`）替换。API key 由 `scripts/net_env.sh` 从共享盘上的私有文件 `/mnt/workspace/data/jiangxu/.secrets/swanlab.env`（`SWANLAB_API_KEY`，权限 600，不进 git）读入。环境 A 受 protobuf 3.20 约束装的是 swanlab 0.6.1，环境 B/C 为 0.10.3。

## 模型与数据（`scripts/setup/download_assets.sh`）

| 路径 | 内容 | 用于 |
|---|---|---|
| `models/openvla-7b` | OpenVLA 7B 基础权重 | E-1、E0 的 SFT 起点 |
| `models/openvla-7b-finetuned-libero-spatial` | 官方原生 OpenVLA Spatial SFT | 调试阶段 Spatial 上的原生参照（不能作四 suite 的 E-1） |
| `models/Openvla-oft-SFT-libero-spatial-traj1` | RLinf 文档用的 OFT Spatial SFT | 环境 B 冒烟 |
| `data/modified_libero_rlds/libero_{spatial,object,goal,10}_no_noops` | LIBERO 四 suite 演示（RLDS，约 10GB） | 两条 SFT 分支（正式实验四 suite 联合，调试用 spatial） |

DDVLA 作者尚未公开权重（GitHub issue #2/#5/#6/#7 均未回复），E0 需要自己按 `finetune.sh` 训练。

## 换 notebook / 云平台任务

1. 共享盘挂载在同一路径 `/mnt/workspace/data/jiangxu`（venv 内写死了绝对路径）；
2. 使用已装好系统库的自定义镜像；否则先运行 `bash /mnt/workspace/data/jiangxu/ddvla-ppo/scripts/setup/install_sys_deps.sh`（apt 系统库，1—3 分钟）；
3. NVIDIA 驱动不低于 570。

venv、Python 解释器、uv、模型都不用重装。

## 重装

环境 B 和 C 必须先后装，不能同时跑（RLinf `install.sh` 会原地修改并还原 `RLinf/pyproject.toml`）；环境 A 可以与它们并行。

```bash
bash scripts/setup/install_envA_ddvla_ref.sh > logs/install_envA.log 2>&1
bash scripts/setup/install_envB_rlinf.sh     > logs/install_envB.log 2>&1
bash scripts/setup/install_envC_openvla.sh   > logs/install_envC.log 2>&1
```

依赖清单在 `logs/env{A,B,C}_freeze.txt`。
