# ddvla-ppo

在 **OpenVLA** 系 VLA 上做 **PPO 后训练**，两条线：

1. **DDVLA（离散扩散动作解码）**：参照 dVLA-RL 做去噪路径 PPO，接进 [RLinf](https://github.com/RLinf/RLinf)，在 LIBERO-Spatial 上从弱 SFT 起点（84%）做到 **99.8%**。
2. **OpenVLA + GR00T flow 头 + ReinFlow**：保留 OpenVLA 主干、换成 GR00T N1.5 的 flow-matching 动作头，用 ReinFlow 的状态相关噪声网做探索。代码与 CPU 单测已完成，**尚未跑 GPU 实验**（`docs/notes/flow_line.md`）。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/spatial_ppo_curves_dark.png">
  <img alt="LIBERO-Spatial success rate per epoch: the E0 5k (84%) start reaches 99.8% at epoch 80; the E0 50k (97%) start reaches 99.0% at step 32" src="results/figures/spatial_ppo_curves_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/start_vs_final_dark.png">
  <img alt="Dumbbell chart: RL start vs final success rate for three runs (84.1 to 97.3, 96.8 to 99.0, 84.2 to 99.8)" src="results/figures/start_vs_final_light.png">
</picture>

## 结果

LIBERO-Spatial，每点 500 个 episode（10 任务 × 50 初始状态），单次评测，评测噪声约 ±0.65。

| 实验 | 起点 | 预算 | Spatial 成功率 |
|---|---|---|---|
| E0 SFT（DDVLA，四 suite 联合，5 万步） | — | — | 95.5–95.7%（E-1 OFT 离散：95.2%） |
| DDVLA PPO run3（bf16，全参数） | E0 5k（84.2%） | 48 epoch | 97.3% |
| **DDVLA PPO（fp16，uniform task）** | E0 5k（84.2%） | 96 epoch | **99.8%**（epoch 80；64/76 = 99.4，96 = 98.2） |
| DDVLA PPO（fp16，好起点） | E0 50k（96.8%） | 到 step 32 | 99.0% |

训练/评测曲线与每步的 KL、ratio、lr 见 [`results/`](results/README.md)；决策过程、失败的尝试与原因见 [`docs/notes/roadmap.md`](docs/notes/roadmap.md)。

## 仓库结构

```
ddvla-ppo/
├── src/ddvla_ppo/        # DDVLA 策略、批量解码、KL 自适应 lr、任务权重等；经 RLINF_EXT_MODULE 注册进 RLinf
├── src/openvla_flow/     # OpenVLA + GR00T flow 头：SFT 胶水、RLinf 策略（ReinFlow）、模型构建
├── configs/              # Hydra 配置（DDVLA PPO / flow PPO / 两个评测配置）
├── scripts/
│   ├── launch/           # 入口：launch.sh、launch_flow.sh、sft_libero4.sh、eval_libero.sh、eval_watch.sh
│   ├── setup/            # 三个环境的安装脚本、系统库、下载
│   ├── diag/ bench/      # 一次性诊断与基准（bf16 噪声地板、ckpt diff、KL 汇总、画图）
│   └── smoke/            # 冒烟与 A/B 对拍脚本
├── tests/                # CPU 单测（87 项）
├── results/              # README 里的图、表与评测摘要（小体积，见其 README）
└── docs/                 # 方案、路线图、解码笔记、PPO 讲解、经验报告、flow 线设计
```

上游的四个仓库以 **git submodule** 钉住 revision（见 `.gitmodules`），克隆时一起拉下来：

```bash
git clone --recurse-submodules git@github.com:<you>/ddvla-ppo.git
# 已经克隆过：git submodule update --init --recursive
```

**不在本仓库**（见 `.gitignore`）：权重 `models/`、RLDS 数据 `data/`、`runs/`（每个 checkpoint 约 113 GB）、各上游仓库的 `.venv`、论文 PDF。

## 上游版本

| 仓库 | revision | 用途 |
|---|---|---|
| [RLinf](https://github.com/RLinf/RLinf) | `c50c60b4` | 训练框架（环境 B） |
| [DiscreteDiffusionVLA](https://github.com/Liang-ZX/DiscreteDiffusionVLA) | `d2efbc4` | DDVLA 官方实现 / SFT 训练器（环境 A） |
| [starVLA](https://github.com/starVLA/starVLA) | `61ea142` | GR00T flow 头来源（MIT，只读了 `model/modules/action_model/`） |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e` | 仿真环境 |

安装：`bash scripts/setup/install_envB_rlinf.sh` 在 `RLinf/` 里建环境 B；DDVLA 与 LIBERO 由 `scripts/setup/install_envA_ddvla_ref.sh` 建环境 A。

## 环境

三个 venv，按用途分开（DDVLA 依赖 `torch 2.2` 与 moojink 的 transformers 分支，RLinf 依赖 `torch 2.11`）：环境 A = DDVLA 官方 + SFT 训练器；环境 B = RLinf + DDVLA 适配器 + flow 线；环境 C = 原生 OpenVLA（历史遗留，E-1 之后没再用）。

```bash
bash scripts/setup/install_envA_ddvla_ref.sh
bash scripts/setup/install_envB_rlinf.sh      # 与 C 不能同时装（RLinf 的 install.sh 会改 pyproject）
bash scripts/setup/install_sys_deps.sh        # OSMesa 等系统库（EGL 在本机 mjr_readPixels 会 abort）
bash scripts/setup/download_assets.sh         # openvla-7b 权重、LIBERO RLDS 数据
```

所有脚本先 `source scripts/net_env.sh`（代理、PyPI 镜像、uv/HF 缓存路径、SwanLab key）。这些路径写死在脚本里，换机器时改这一个文件；训练用 `MUJOCO_GL=osmesa` 做 CPU 渲染。

## 怎么跑

```bash
# SFT：四个 LIBERO suite 联合（环境 A）
bash scripts/launch/sft_libero4.sh ddvla            # E0：DDVLA 离散扩散
bash scripts/launch/sft_libero4.sh oft_discrete     # E-1：OpenVLA-OFT 离散 token
bash scripts/launch/sft_libero4.sh flow             # flow 线：OpenVLA + GR00T 头

# PPO（环境 B）：DDVLA 线 / flow 线
bash scripts/launch/launch.sh libero_spatial_ppo_ddvla runner.max_epochs=48
bash scripts/launch/launch_flow.sh libero_spatial_ppo_openvla_flow \
    actor.model.model_path=<flow SFT checkpoint> runner.max_epochs=48

# 评测：LIBERO 标准协议（每 suite 10 任务 × 50 状态）
bash scripts/launch/eval_libero.sh <checkpoint_dir> ddvla spatial
bash scripts/launch/eval_libero.sh <checkpoint_dir> flow spatial
```

训练配置继承 RLinf 的 `env/*`、`hybrid_engines/fsdp` 默认值，只需覆盖模型与算法部分。

## 关键工程发现

这些是踩过的坑，细节都在 `docs/notes/` 里：

- **bf16 噪声地板**：50k 之后，一次微小更新造成的 chunk-level `|ratio−1|` 天然有 0.3+ 的 bf16 噪声（`scripts/diag/bf16_noise_floor.py`），KL 自适应 lr 在这之后失效；改 fp16 后地板降到 0.08 量级，才能继续训练。
- **`micro_batch_size` 必须等于 rollout 每次前向的 batch**：LoRA B≠0 后 bf16 GEMM 结果随 batch 变化，不等时 approx_kl 0.22，相等时精确为 0。
- **critic warm-up 按优化步计数**，预热期 actor 冻结，此时的 "KL=0" 检查无效。
- **ReinFlow 的 log-prob 尺度**：σ∈[0.08,0.16] 时一个决策（8×7）的 log-prob 约 +50，PPO ratio 对参数变化极敏感 —— flow 线第一次跑之前必须先扫 lr。
- **`finetune.py` 只支持 LoRA**：全参数 SFT 需要在入口脚本里去掉 assert 并替换保存逻辑，否则模型会写进 `lora_adapter/` 子目录。

## 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/notes/roadmap.md`](docs/notes/roadmap.md) | 路线与决策记录（**先读**）、结果表、清理记录 |
| [`docs/notes/flow_line.md`](docs/notes/flow_line.md) | flow 线设计、公式、运行方式、进度与下一步 |
| [`docs/notes/spatial_ppo_lessons.md`](docs/notes/spatial_ppo_lessons.md) | Spatial PPO 经验报告 |
| [`docs/notes/ppo_training_explained.md`](docs/notes/ppo_training_explained.md) | RLinf 的 PPO 每一相在算什么 |
| [`docs/notes/ddvla_decoding_notes.md`](docs/notes/ddvla_decoding_notes.md) | DDVLA 解码代码阅读 |
| [`docs/notes/eval_matrix_e0.md`](docs/notes/eval_matrix_e0.md) | 去噪轮数 / 词表 / 贪心 vs 采样的评测矩阵 |
| [`docs/notes/eval_speed.md`](docs/notes/eval_speed.md) | LIBERO 评测提速（3.6×） |
| [`docs/notes/adapter_design.md`](docs/notes/adapter_design.md) / [`backlog.md`](docs/notes/backlog.md) / [`smoke_diag_records.md`](docs/notes/smoke_diag_records.md) | 适配器设计、待办、冒烟与诊断结论 |

## 未完成 / 下一步

flow 线的代码与单测已完成，未跑 GPU：SFT（head-only 冒烟 → 全参数 30k 步）→ 评测挑弱起点 → RL 2 步冒烟（扫 lr）→ Spatial ReinFlow PPO。命令与注意事项见 `docs/notes/flow_line.md` §7。

## 引用

- RLinf: <https://github.com/RLinf/RLinf>
- OpenVLA / OpenVLA-OFT: <https://github.com/openvla/openvla>
- DDVLA (arXiv 2508.20072)、dVLA-RL (arXiv 2606.23623)、ReinFlow (arXiv 2505.22094)
- GR00T N1.5 flow 头：经 starVLA（MIT）移植，原始版权 NVIDIA（Apache-2.0），文件头保留
