# 基于 OpenVLA 与 RLinf 的离散扩散 VLA PPO 后训练：项目规划与实验方案

> 制定日期：2026-10-29。  
> 更新：加入原生 OpenVLA + SFT 基线，补充“最后一步生成项 PPO”的直观解释；2026-10-30 增加运行环境（§4.3），范围改为四 suite 联合训练、沿用 LIBERO 标准评测协议（§3.2、§8、§9）；2026-11-02 E-1 改为 OpenVLA-OFT 离散 token 版（§7.0），PPO 超参数对齐 dVLA-RL（§12）。  
> 项目目标：完成一个可复现、可评测、能清楚解释技术细节的机器人强化学习工程项目。  
> 技术路线：**OpenVLA 底座 → DDVLA 离散动作生成 → 借鉴 dVLA-RL 的去噪路径 PPO → RLinf 训练与评测**。  
> 范围约定（2026-10-30 更新）：**正式实验在 LIBERO 四个 suite（Spatial、Object、Goal、Long/`libero_10`，共 40 个任务）上联合训练一个模型，按 suite 分别评测**；调试阶段只用 `libero_spatial`（先其中 1—2 个任务）。  
> 本文是实施规划与预算草案，不表示已经完成模型接入、SFT 或 PPO 训练。

## 1. 先回答：到底跑几组实验？

完整版本跑 **4 组设置，共 6 次 PPO 训练**。优先完成前三组，最后一步消融列为可选补充：

| 编号 | 实验组 | 正式训练 seed | PPO 训练次数 | 回答的问题 |
|---|---|---|---:|---|
| E-1 | OpenVLA-OFT（离散 token 一次并行解码）+ 四 suite 联合 SFT，不做 RL | 单独 1 个 SFT checkpoint | 0 | 同样输入与动作表示下，一次并行解码表现如何？ |
| E0 | 同一个 DDVLA SFT checkpoint，不做 RL | 无新增训练 seed | 0 | 模型原本能做到什么程度？ |
| E1 | DDVLA + 完整去噪路径 token 生成项 + PPO | 42、123、2026 | 3 | 加入 PPO 后是否改善任务成功率？ |
| E2（可选） | 同一 DDVLA + 仅最后一步生成项 + PPO | 42、123、2026 | 3 | 计入完整去噪路径与最后一步近似有何差异？ |
| **完整版本合计** | **4 组设置** | **两组 PPO 各 3 个 seed** | **6** | **原生方案参照 + RL 效果对照 + 一个方法消融** |

42、123、2026 是 PPO 训练随机种子，不是 3 个不同 SFT checkpoint。**E0/E1/E2 共享一个 DDVLA SFT 起点；E-1 使用单独的 OpenVLA-OFT SFT checkpoint。**两条 SFT 分支尽量从同一 OpenVLA 基础权重出发、使用同一套演示数据，不能再称“所有组共享同一 SFT checkpoint”。

另外单独计算：

- **SFT 准备：0—2 次训练，按两条分支分别计算。**OpenVLA-OFT SFT 和 DDVLA SFT 各需一个兼容 checkpoint；都没有时各训练一次，共 2 次。若复用公开权重，必须核对训练数据、基础权重和输入配置；不一致时只作方案参照，不能声称严格控制了动作生成机制以外的变量。
- **短程调试：最多 2 次 pilot。**验证概率、奖励、critic 和吞吐，不作为正式结果。
- **可选推理消融：0 次训练。**正式训练结束后，对 checkpoint 改生成步数做评测；属于额外评测，不能混入主表。

优先交付 **E-1 + E0 + E1：3 组设置、3 次正式 PPO 训练**。这条主线可以展示“一次并行解码 SFT → 多步离散去噪 SFT → 离散去噪路径 PPO”三种方案的实际表现。E2 用来理解内部路径更新的作用，不是项目能否成立的硬门槛。

不安排 GRPO、mask 代理奖励、chunk 分叉、RoboTwin、连续 FM 模型、MM-ACT 跨骨干对照，也不做大规模超参数网格搜索。

## 2. 项目定位与成功标准

### 2.1 这是方法迁移与工程实现，不是原论文数值复现

dVLA-RL 的论文骨干是 MM-ACT；本项目采用 OpenVLA 系 DDVLA，因此应称为：

> 在 OpenVLA 系离散扩散 VLA 上，参考 dVLA-RL 实现去噪路径 PPO 后训练，并接入 RLinf，在 LIBERO 四个 suite 上验证。

不承诺复现原论文的 99.7%，也不把原论文训练过程中取得的最佳在线成功率直接当成本项目独立测试集的对照值。[R1]

### 2.2 项目有三个层次的验收

| 层次 | 验收要求 | 完成后能说明什么 |
|---|---|---|
| 工程正确 | SFT 可正常执行；采样与重算对齐；PPO 可更新、保存、恢复；评测可重复 | 完成端到端后训练实现 |
| 实验可信 | 同起点、同预算、固定评测集、3 个训练 seed；报告效果与成本 | 有可核查的对照实验 |
| 效果改善 | E1 相对 E0 有实际提升，并分析跨 seed 和逐任务稳定性 | 可以在简历中写实测提升 |

前两层不依赖提前保证第三层。若提升不显著，应分析是否是 SFT 接近饱和、交互预算不足、奖励稀疏或实现不匹配，而不是只挑一条好看的曲线。

## 3. 模型与基准选择

### 3.1 模型选择

采用 DDVLA 官方实现作为模型侧参考：它基于 OpenVLA，并沿用 OpenVLA-OFT 的部分实现，提供 LIBERO 的离散扩散微调与评测流程。[R2]

模型第一版配置建议：

| 项目 | 起步方案 | 实施约束 |
|---|---|---|
| 视觉语言底座 | OpenVLA 7B 系，具体 revision 随 checkpoint 固定 | 不从零预训练 |
| 动作生成 | DDVLA 多步 masked decoding | 不能用普通自回归 OpenVLA 冒充离散扩散策略 |
| 训练参数 | SFT：LoRA rank 32（all-linear）；RL：在 SFT 的 LoRA 上继续训练 + 新增 value head | 2026-11-02 定。SFT 沿用 DDVLA/OFT 官方配方（DDVLA `finetune.py` 只支持 LoRA）；E-1 与 E0、E1 与 E2 各自同一训练方式。RLinf 默认 `is_lora: False`（全量），配置时须显式开 LoRA。LoRA 不训练 embedding，`<mask>` 嵌入保持初始值；优化器状态和可训练参数需记录 |
| 观测 | 沿用选定 DDVLA checkpoint 的视角、本体状态和预处理 | 不为了接框架而静默删掉输入模态 |
| chunk 长度 | 沿用 SFT checkpoint，预期以官方 8 步配方为起点 | 加载后核对实际值；不能只看文件名猜 |
| 生成步数 | $K=2$，对齐 dVLA-RL 的 LIBERO 设置（其附录 C） | DDVLA 原生为 12；SFT 时 mask 比例随机采样，K=2 推理无需重训，但需先测 SFT 起点在 K=2 下的成功率并记录与 K=12 的差距 |
| 解码规则 | 离散 mask 去噪 + 按置信度的 Gumbel-TopK 固定位置 + cosine 调度；不做二次重掩码，不用 token critic | 即 DDVLA 在 LIBERO 上实际启用的配置，与 dVLA-RL 的调度器一致；每个位置只固定一次 |
| 采样支持集 | 只在 256 个动作 bin token 上采样，其余 logits 置 −inf | DDVLA 原实现在 32000 个文本 token 上采样；rollout、重算与 E0 评测统一用同一规则 |

OpenVLA 的普通 SFT 权重、OpenVLA-OFT checkpoint 和 DDVLA checkpoint 不可不经验证地互换。能加载权重不等于动作分布、attention mask、action tokenizer 和归一化统计匹配。

E-1 使用 OpenVLA-OFT 的离散 token 并行解码版（详见 §7.0），需在本项目四 suite 演示数据上自行 SFT。RLinf 文档所用的 `Openvla-oft-SFT-libero-spatial-traj1` 是 Spatial 单 suite、单条演示的低数据权重，只用于环境 B 冒烟，不能作 E-1；OpenVLA 官方的单 suite 权重（如 `openvla-7b-finetuned-libero-spatial`）同样只作调试参照。[R5]

DDVLA 官方是逐 suite 单独训练并报告；本项目四 suite 联合训练是自定的配方，没有可直接对照的官方数字。官方单 suite 结果只作数量级参考。

目前没有在这个项目中验收过可直接启动 RL 的 DDVLA checkpoint，因此将“确认 checkpoint 或先做 SFT”列为第一道关卡，而不是默认模型已经准备好了。

### 3.2 四 suite 联合训练，调试用 LIBERO-Spatial

正式实验训练**一个共享多任务模型**，覆盖 Spatial、Object、Goal、Long 四个 suite 共 40 个任务；不是每个 suite 或每个任务分别训练一个模型。SFT 使用 `openvla/modified_libero_rlds` 中四个 `*_no_noops` 数据集的混合；PPO 按任务均衡采样，记录每个 suite、每个任务获得的 episode 数与环境步数。参考：RLinf 的 `libero_130` 也是多 suite 联合训练。[R2—R4]

调试阶段（P2、P3）只用 `libero_spatial`，先其中 1—2 个任务：Spatial 任务短、SFT 成功率较高，便于快速验证概率、奖励和吞吐。调试得到的超参数在正式四 suite 联合实验前冻结。

联合训练的主要风险是 LIBERO-10（长程任务）：SFT 成功率通常最低，容易整批失败、缺少学习信号；critic 也需依赖语言指令区分不同任务的价值。主表按 suite 分列，显式展示提升是否集中在某些 suite，不能只汇报平均值或成功率最高的 suite。

## 4. 技术架构与主要开发工作

```text
LIBERO 观测
    ↓
DDVLA / OpenVLA：K 步离散动作生成
    ├─ 最终动作 chunk → 执行 → 奖励、下一观测、终止信息
    └─ 内部 token 序列、有效生成位置、旧 log-prob、旧 value
                          ↓
                    RLinf rollout 数据
                          ↓
            新策略重算同一条保存路径的 log-prob
                          ↓
                 GAE + PPO actor/value loss
                          ↓
              LoRA/value head 更新、权重同步
                          ↓
                    独立验证与测试
```

### 4.1 框架复用什么？

RLinf 提供模型注册、环境执行、训练调度、PPO/GAE、分布式后端及 checkpoint 基础设施。官方新模型接入文档定义了生成阶段保存 `forward_inputs`、训练阶段据此重算 log-prob/value 的接口。[R3]

优先用外部扩展模块注册模型，把项目代码与上游依赖分开，锁定 RLinf commit。独立 worker 也要加载同一注册模块，不能只在 driver 注册。

### 4.2 本项目真正需要完成的部分

| 模块 | 工作内容 | 验收点 |
|---|---|---|
| 模型加载与预处理 | 适配 OpenVLA/DDVLA 权重、LoRA、图像与动作转换 | 与模型侧独立评测输出一致 |
| rollout 解码 | 记录每步实际输入 token、采样 token、有效生成位置 | 可以回放并重算，而非只剩最终动作 |
| 概率重算 | 新参数评价旧路径，严格匹配采样分布设置 | 参数未改时，新旧 log-prob 一致 |
| value 分支 | 提供环境决策的价值估计 | 输入不泄漏采样后的动作或未来状态 |
| loss 对接 | 明确按路径聚合再求 ratio，接 PPO 和 GAE | 避免框架默认 token-level reduction 改了目标 |
| 数据与时间对齐 | 对齐 chunk、奖励、终止、截断、bootstrap | 短轨迹人工算例与代码相符 |
| 评测与产物 | 固定状态集、保存配置、曲线、视频和结果表 | 其他人能按命令重跑 |

注册模型不是全部工程量。最值得在项目中讲清楚的是**生成分布、缓存数据、训练目标三者一致**。

### 4.3 运行环境：三个相互隔离的虚拟环境

DDVLA 官方实现的包名同为 `openvla-oft`，固定 `torch==2.2.0` 并依赖 `moojink/transformers-openvla-oft` 分支（提供并行解码所需的双向注意力）；RLinf 当前锁定 `torch==2.11.0`、`transformers>=4.51`。原生 OpenVLA 与 DDVLA 又都提供 `prismatic` 包，装在一起会互相覆盖。因此按用途拆成三个环境，不在一个环境里混装：

| 环境 | 路径 | 用途 | 安装方式 |
|---|---|---|---|
| A：DDVLA 官方参考 | `third_party/DiscreteDiffusionVLA/.venv`（Python 3.10） | P0/P1：复现官方 Spatial 评测、DDVLA SFT（E0）；作为模型输出与 log-prob 的对齐基准 | 按 DDVLA `SETUP.md` 与 `LIBERO.md`：`pip install -e DiscreteDiffusionVLA`、`pip install -e LIBERO`、`libero_requirements.txt`、`numpy==1.26.0`、`flash-attn==2.5.5` |
| B：RLinf + DDVLA | `RLinf/.venv` | P2—P5：模型适配、rollout/重算、PPO（E1/E2） | `bash requirements/install.sh embodied --model openvla-oft --env libero`，再以 `uv pip install -e --no-deps` 用本地 DDVLA 替换其中的 `openvla-oft` |
| C：原生 OpenVLA | `RLinf/.venv-openvla` | 备用：E-1 已改为 OFT（§7.0），在环境 B 中训练评测；C 仅在需要原生 OpenVLA 参照时使用 | `bash requirements/install.sh embodied --model openvla --env libero --venv .venv-openvla` |

- 环境 A 是“与模型侧独立评测输出一致”这条验收的基准。环境 B 中同一 checkpoint、同一观测的动作与 log-prob 要与 A 比对；不一致时先排查依赖版本差异，再查适配代码。
- 仿真统一用原生 LIBERO（`--env libero`），不用 `maniskill_libero`，与 DDVLA 评测路径一致。DDVLA README 指出成功率受 `mujoco`、`diffusers` 版本影响（Spatial 评测为 `mujoco==3.3.6`、`diffusers==0.30.3`），各环境实际版本记入依赖清单。
- 代码位置：本项目所有内容收在 `/mnt/workspace/data/jiangxu/ddvla-ppo/` 下（`RLinf/`、`third_party/{DiscreteDiffusionVLA,LIBERO}/`、`docs/`、`scripts/`、`models/`、`data/`、`logs/`）；用户目录下的其他仓库不受影响。uv、Python 解释器、uv 缓存、HF 缓存是可供其他项目共用的工具缓存，放在用户目录 `/mnt/workspace/data/jiangxu/` 下的隐藏目录（`.local/bin`、`.uv-python`、`.uv-cache`、`.hf-home`），与项目在同一文件系统。
- venv 位置沿用各上游仓库的约定：每个环境放在负责安装它的仓库根目录。RLinf `install.sh` 默认建 `.venv`，CI 也用 `source .venv/bin/activate`，多环境用 `--venv .venv-<name>`（`.gitignore` 已忽略 `.venv`、`.venv-*`）；DDVLA 的 `.gitignore` 同样忽略 `.venv`。不使用 Docker 镜像的 `/opt/venv/<name>` + `switch_env` 布局，也不改动 `/opt`。
- 安装脚本：`/mnt/workspace/data/jiangxu/ddvla-ppo/scripts/setup/install_envA_ddvla_ref.sh`、`install_envB_rlinf.sh`；日志与 `uv pip freeze` 结果写入 `/mnt/workspace/data/jiangxu/ddvla-ppo/logs/`。
- 换机可用：`scripts/net_env.sh` 设置代理、京东 PyPI 镜像，并把 `uv`（`.local/bin`）、Python 解释器（`UV_PYTHON_INSTALL_DIR=.uv-python`，只用 uv 管理的 Python）与缓存（`.uv-cache`）都放在共享盘 `/mnt/workspace/data/jiangxu` 下，venv 不依赖系统盘上的 `/usr/bin/python` 或 `/root`。换 notebook 后只需保持共享盘挂载路径不变，并运行 `scripts/setup/install_sys_deps.sh` 重装 apt 系统库（EGL、OSMesa、ffmpeg 等，来自 RLinf `requirements/sys_deps.sh`）；新机器 NVIDIA 驱动版本不低于当前（570，CUDA 13.0）。
- 环境 C 只服务 E-1，可在 A、B 打通后再装。

**2026-10-30 安装核对记录（无 GPU 可用，仅 CPU 检查）：**

| 项目 | 环境 A | 环境 B |
|---|---|---|
| Python / torch | 3.10.22 / 2.2.0+cu121 | 3.11.14 / 2.11.0+cu130 |
| transformers / flash-attn | 4.40.1（moojink 分支）/ 2.5.5 | RLinf 锁定版本 / 2.8.3 |
| mujoco / robosuite / diffusers | 3.3.2 / 1.4.1 / 0.30.3 | 3.3.7 / 1.4.1 / 0.30.3 |
| LIBERO 来源 | 上游仓库 `8f1084e`（editable，compat 模式） | PyPI `rlinf-libero==0.1.3` + HF `RLinf/LIBERO-assets` |

- 两边 `libero_spatial` 的 bddl 与初始状态文件逐个 md5 相同（10 任务，每任务 50 个初始状态，即 §8.1 标准协议所用状态）；`benchmark/__init__.py` 只差 `torch.load(..., weights_only=False)`。
- CPU（OSMesa）冒烟：两环境都能建 Spatial 任务 0、加载初始状态 0、执行 10 步并渲染双相机，末端位姿一致；图像均值有 0.1 级差异，可能来自 mujoco 版本不同。A/B 对齐时需固定 mujoco 版本或记录该差异；DDVLA 的 Spatial 评测用 `mujoco==3.3.6`。
- 每个 venv 通过 `activate` 设置独立的 `LIBERO_CONFIG_PATH=$VIRTUAL_ENV/.libero`，不共用 `~/.libero`；HF 缓存设为共享盘 `.hf-home`。
- 环境 A 额外固定 `tensorflow-metadata==1.14.0`（TF 2.15 要求 protobuf<5）。
- 依赖清单：`logs/envA_freeze.txt`、`logs/envB_freeze.txt`。
- **2026-11-02 GPU 冒烟（环境 B，8×H200）**：`scripts/smoke/smoke_rlinf_oft_grpo.sh` 跑 RLinf 官方 OFT GRPO（LIBERO-Spatial，权重 `Openvla-oft-SFT-libero-spatial-traj1`，64 个并行环境，2 轮）端到端通过：rollout、GRPO 更新、权重同步、checkpoint 保存都正常。EGL 渲染在 `mjr_readPixels` 处间歇性 abort（见 `docs/notes/backlog.md`），改用 OSMesa 后稳定：每轮 rollout（64 环境 × 512 步）约 175 s，actor 更新约 35 s，权重同步约 25 s；`success_once` 0.44 / 0.42。第 1 步 `actor/ratio` 均值 0.73、`approx_kl` 0.86，说明 rollout 与训练两端的 log-prob 并不一致（RLinf 默认 `recompute_logprobs` 关闭），这正是 §11.1 零更新检查要排除的问题，自研模型接入时必须先过这一关。DDVLA 官方评测（环境 A）的 GPU 冒烟待做。
- 环境使用说明：`/mnt/workspace/data/jiangxu/ddvla-ppo/README.md`。

**模型与数据（`scripts/setup/download_assets.sh`，存放于共享盘 `models/`、`data/`）：** OpenVLA 7B 基础权重 `openvla/openvla-7b`；原生 OpenVLA Spatial SFT `openvla/openvla-7b-finetuned-libero-spatial`（仅调试阶段作 Spatial 原生参照，不能作四 suite 的 E-1）；RLinf 文档所用 OFT Spatial SFT `Haozhan72/Openvla-oft-SFT-libero-spatial-traj1`（仅用于环境 B 冒烟）；LIBERO 四个 suite 演示 `openvla/modified_libero_rlds`（`libero_{spatial,object,goal,10}_no_noops`，约 10GB）。

**DDVLA 权重未公开**（截至 2026-10-30，HF 无官方权重，GitHub issue #2/#5/#6/#7 未获回复）。因此 E0 的 DDVLA SFT checkpoint 需要按 `finetune.sh` 自行训练（官方配方：8×A100、每卡 batch 8、LoRA r=32、lr 5e-4、32 万步），这是 P1 的主要计算开销，需在 GPU 预算中单列。

## 5. PPO 的具体数学口径

### 5.1 去噪路径与环境轨迹分开命名

设一次环境决策输出 $C$ 步、每步 $D$ 维动作，离散 token 总数为 $L=C\times D$，具体 tokenizer 若不满足此关系则按实际长度定义。内部有 $K$ 次去噪：

$$
x^K\rightarrow x^{K-1}\rightarrow\cdots\rightarrow x^0.
$$

机器人执行的是 $x^0$ 解码后的动作；中间 $x^k$ 是生成状态，不是机器人已经执行过的状态。

### 5.2 主方法使用“token 生成项的路径替代目标”

对第 $k$ 步，记实际从 mask 变成 token 的位置集合为 $M_k$。定义：

$$
\tilde\ell_\theta(\tau,o)
=\sum_{k=K}^{1}\sum_{j\in M_k}
\log p_\theta(x_j^{k-1}\mid x^k,o).
$$

新旧策略比为：

$$
\tilde\rho_i
=\exp\big(\tilde\ell_\theta(\tau_i,o_i)-\tilde\ell_{\rm old}(\tau_i,o_i)\big).
$$

然后最小化：

$$
L_{\rm actor}
=-\mathbb E_i\left[
\min\left(\tilde\rho_i\hat A_i,
\operatorname{clip}(\tilde\rho_i,1-\epsilon,1+\epsilon)\hat A_i\right)
\right].
$$

这是借鉴 dVLA-RL 的实践方式。若 mask 选择依赖当前网络置信度而未计入其选择概率，这个目标属于 **surrogate**，不宣称是最终动作精确似然或完整调度路径精确似然。[R1，§4.1—4.2]

不可微排序并不意味着离散选择不能用策略梯度；这里的具体问题是联合选择概率和生成概率如何定义与计算。本项目先实现并验证该替代目标，不做新的调度概率理论。

本项目不启用二次重掩码（§3.1），每个位置只被固定一次，各轮 $M_k$ 互不相交、并集为全部 $L$ 个位置。因此第 $k$ 轮的输入 $x^k$ 可由最终动作 $x^0$ 与每个位置的固定轮次还原，rollout 只需保存这两项和逐位置旧 log-prob（与 dVLA-RL 算法 1 第 27 行的重建方式一致）。

### 5.3 为什么不能直接用框架默认 token-level ratio？

“各 token 的 log-prob 求和，再指数得到路径 ratio”和“各 token 分别求 ratio、分别 clip，再平均 loss”是不同目标。

E1 要在模型适配或自定义 loss 层明确完成路径聚合，保留一个环境决策对应一个优势的关系。不能让通用 `logprob_type` / reduction 默认值替你决定方法。

对数概率使用 FP32 累加。只在有效 token 上取值，处理 padding 和空集合；不要为了隐藏溢出随意 clamp ratio 而不记录这项算法改动。

### 5.4 value head 与 GAE

第一版考虑共享观测编码、增加小型 value head。它必须根据**采样动作之前**的观测表示估计 $V(o_h)$。如果 backbone 是双向注意力，取含已生成动作 token 的 hidden state 可能泄漏动作，不能直接作为状态价值输入。

一种可检验方案是在全 mask 动作输入的首次前向中取观测相关特征；具体位置与 attention 规则在实现时核验。必要时让 value 用独立的观测前向，先保证含义正确，再优化成本。

PPO 的 critic 仍需要学习；没有 critic 不稳定性的神奇消除。应监控 value loss、explained variance、预测值分布，必要时做短暂 critic warm-up，并记录设置。

### 5.5 chunk、折扣与终止口径

本项目将一次已执行 chunk 视为一个宏观决策。若这次实际执行 $c_h$ 个物理步，按物理步折扣 $\gamma$：

$$
R_h=\sum_{j=0}^{c_h-1}\gamma^j r_{h,j},\qquad \Gamma_h=\gamma^{c_h}.
$$

其 TD 误差是：

$$
\delta_h=R_h+\Gamma_h b_hV(o_{h+1})-V(o_h).
$$

其中 $b_h$ 表示是否允许 bootstrap：真实任务终止通常为 0；仅因 rollout 批次截止则应从正确的末端观测 bootstrap。time-limit 是任务终点还是外部截断，要在本项目配置中统一定义。

GAE 递推可写作 $\hat A_h=\delta_h+\Gamma_h\lambda m_h\hat A_{h+1}$，$m_h$ 防止跨 episode 传播；这里的 $\lambda$ 按宏观决策定义。不能把 auto-reset 后的新初始观测当作上一轨迹末端观测。

如果实现选择按 chunk 定义固定折扣，也可以，但必须换成对应的 MDP 定义并明确记录。两种口径不能混着用。

## 6. 第一版奖励：仅使用环境成功信号

采用清晰的 episode 成功目标：

- 首次满足任务成功条件，发放 1，并结束 episode；
- 其他步骤为 0；
- 失败或达到预先规定的任务时限，结束并记录原因。

这需要检查实际 LIBERO/RLinf wrapper 的行为：是否重复发成功奖励、是否忽略 termination、是否用相对奖励、是否自动 reset。不能只设置一个字段就假定得到了上述定义。

不使用距离奖励、接触奖励、mask 置信度奖励和 learned reward model。这样 E0 与 E1 比较的是最直接的任务成功效果，没有额外监督来源的差异。

PPO 可用有限 horizon 的 rollout 加 bootstrap 更新，不要求每次优化前所有环境都跑到 episode 结束；但稀疏任务仍需要足够的成功或有信息的经验。全失败情况下 critic 不会凭空创造可验证的任务进展。

## 7. 正式实验矩阵与对照解释

### 7.0 E-1：OpenVLA-OFT（离散 token 并行解码）+ SFT，解码方式对照

2026-11-02 起 E-1 由原生 OpenVLA 改为 OpenVLA-OFT 的离散 token 版（RLinf `openvla_oft` 所用形式）：2 相机 + 本体状态、8 步 chunk、双向注意力、256 bin 动作 token，一次前向并行输出全部 56 个 token，用交叉熵 SFT。它与 DDVLA 的输入、骨干和动作表示一致，差别只在动作生成：一次并行解码，还是 K 轮 mask 去噪。dVLA-RL 把 1 步并行解码视为去噪路径 $K=1$ 的退化情形，E-1 对应的正是这一端。

在与 E0 相同的四 suite 演示数据上做 SFT，不做 PPO，在环境 B 中训练与评测。保存独立权重指纹、数据 manifest、训练曝光量及计算成本。不用 OFT 官方的 L1 回归连续动作头：它不给出动作概率，与 E0 的动作表示也不同。原生 OpenVLA（自回归、单相机、单步动作）不再训练，只引用公开数字作背景。

它与 E0 回答“同样的输入和动作表示下，一次并行解码与多步离散去噪的 SFT 效果及成本差异”；E0 与 E1 才是“在同一离散扩散 SFT 起点上加入 PPO”的直接对照。按实际曝光的演示样本及 GPU-hours 记录 SFT 预算，单纯相同 optimizer step 不代表相同训练量。

第一版 E-1 和 E0 各训练一个 SFT checkpoint，节省预算。这意味着二者比较不能估计 SFT 训练种子方差；3 个 PPO seed 只评估从固定 E0 出发的 RL 稳定性。

由于 DDVLA 训练时 mask 比例随机采样、包含全 mask 输入，同一个 E0 权重也可以用 $K=1$ 解码。可选推理消融 O1 中的 $K=1$ 与 $K=2$ 对比，是“同一权重、只改解码步数”的补充证据，与 E-1 互相印证。

### 7.1 E0：离散扩散 DDVLA + SFT

固定 DDVLA SFT checkpoint、解码步数 $K_*$、温度、调度、相机、本体状态、动作归一化和控制参数。评测后保存逐 episode 结果，作为 E1/E2 共享的起点。

E0 没有“3 个 PPO seed”。可以重复随机推理测采样方差，但不能把同一 SFT checkpoint 复制三遍，冒充三个独立训练结果。

### 7.2 E1：完整生成路径 PPO，主实验

使用第 5 节的全路径 token 生成项。初始模型与 E0 完全相同；每个 seed 独立训练 LoRA 与 value head。

核心问题：在指定总交互预算内，四 suite 标准评测的成功率有没有改善，改善是否跨多个 suite、任务和 seed 出现？

### 7.3 E2：仅最后一步生成项，可选消融

这里的“最后一步”是**生成一段动作时，模型内部的最后一轮去噪**，不是 episode 最后一刻，也不是 chunk 里的最后一个物理动作。

下面用 6 个动作 token、4 轮去噪举例。`M` 表示未知位置，字母表示已生成的 token；为方便说明，示例不包含重新 mask：

```text
初始输入   [M, M, M, M, M, M]
第 1 轮    [a, M, c, M, M, M]   新生成位置：1、3，log-prob 合计 l1
第 2 轮    [a, b, c, M, e, M]   新生成位置：2、5，log-prob 合计 l2
第 3 轮    [a, b, c, d, e, M]   新生成位置：4，   log-prob 合计 l3
第 4 轮    [a, b, c, d, e, f]   新生成位置：6，   log-prob 合计 l4
最终执行   把 [a,b,c,d,e,f] 解码为动作，再与环境交互
```

E1 以 $l_1+l_2+l_3+l_4$ 构造新旧比；E2 只以 $l_4$ 构造新旧比。**两者都做四轮生成、执行完整动作并收集环境奖励**，不同的只是 PPO 目标使用了哪些生成项。由于参数共享，E2 的更新也可能间接改变其他轮次的预测；不能说它只修改最后一个物理动作。

它的作用是做一个诊断对照：省略前面生成项，实际会带来什么变化。它不是另一套独立的 PPO 算法，也没有预先保证其效果一定更差。

与 E1 使用完全相同的 $K_*$ 步 rollout，但更新只计最后一步实际生成位置：

$$
\tilde\ell_\theta^{\rm last}(\tau,o)
=\sum_{j\in M_1}\log p_\theta(x_j^0\mid x^1,o).
$$

E2 **不是**把采样改成一步，也不是随机 mask 最终动作重算 CE。只是从相同多步路径中丢弃此前生成项。实现时固定 mask 规则，使最后一步有有效位置，并报告每步有效 token 数。

按本项目实际设置（chunk 8 × 7 维 = 56 个 token，$K_*=2$，cosine 调度），第 1 轮固定 17 个位置、第 2 轮固定 39 个：E1 的路径 log-prob 累加全部 56 项，E2 只累加第 2 轮的 39 项。dVLA-RL 图 3 的 trajectory-level 与 last-step 对比也是在 2 步和 4 步去噪下做的。

E2 是本项目定义的消融；无官方代码时，不宣称与原论文所有 last-step 实现细节完全一致。

只有 $K_*>1$ 且前面轮次确有生成项时，这个消融才有意义。若 $K_*=1$，E1/E2 目标相同，不再重复训练 E2。

解释边界：E1 与 E2 不仅改变所用内部步骤，也改变参与更新的 token 数和梯度尺度。因此结果只能说明这两种具体目标的经验差异，不能单靠该表证明所有收益都来自“更准确的信用分配”。记录有效 token 数、梯度范数和 clipping 统计，不静默给某组单独调优。

### 7.4 必须固定的条件

下表的严格同设置要求针对 E1/E2。E-1 与 E0 的 SFT 方案比较按第 7.0 节对齐可共享条件，保留并披露原生架构差异。

| 维度 | 公平性要求 |
|---|---|
| 初始化 | 同一 SFT 权重、tokenizer、LoRA 起点、value 初始化规则 |
| rollout | 同样的任务集、reset 分布、温度、调度、$K_*$、chunk 执行方式 |
| 预算 | E1/E2 同一物理环境步数预算，评测与调试成本另列 |
| 更新 | 同学习率、update epochs、batch 设置、value loss、正则规则 |
| checkpoint 选择 | 同样的验证频率与选取规则 |
| 测试 | 同一组初始状态与推理随机种子，不用于调参 |

E2 与 E1 训练后访问到的状态自然会不同，这属于策略变化的结果，不可能也不需要强制得到完全相同的 rollout 数据。

## 8. 数据、验证与测试：沿用 LIBERO 标准协议

### 8.1 评测协议

采用 LIBERO 社区通用的标准协议，不另建初始状态划分清单：每个 suite 10 个任务 × 每任务 50 个官方初始状态，每 checkpoint 每 suite 500 episodes，四个 suite 合计 **2,000 episodes**。这与 DDVLA、OpenVLA-OFT、RLinf 报告结果的口径一致，便于与公开数字参照。[R4]

已知局限，需在报告中写明：PPO 训练与测试使用同一批 50 个初始状态，测试不是初始状态持出评测；SFT 演示数据来历也无法完全审计。因此结论是“同一标准协议下的成功率变化”，不宣称 OOD 或零泄漏泛化。

固定每个 (suite, task, 初始状态) 的推理随机种子，所有方法共用同一份评测配置。主表的 E-1 在环境 C、E0/E1/E2 在环境 B 评测，二者共享 RLinf LIBERO 封装、`rlinf-libero` 与 mujoco 版本（§4.3）。

### 8.2 最终测试量

完整版本含 E-1/E0 各 1 个 checkpoint，加 E1/E2 各 3 个 checkpoint：

$$
N_{\rm final\ eval}=(1+1+3+3)\times2000=16{,}000\text{ episodes}.
$$

优先版本 E-1 + E0 + E1：$(1+1+3)\times2000=10{,}000$ episodes。

逐 suite 每任务 50 次试验；若差异小，优先增加每个初始状态的独立随机推理重复，并保留“同状态重复”的分组结构，不把重复同一个确定性执行当作新独立样本。

### 8.3 checkpoint 选择与汇报

标准协议下没有与测试分离的验证集，若按测试成功率挑 checkpoint 会造成选择偏差，因此：

- 主表使用**预先约定的固定 checkpoint**：每个 run 达到冻结的环境步数预算时的最后一个 checkpoint，不按测试成绩挑选。
- 训练中只做轻量监控评测（每任务前 5 个初始状态，四 suite 共 200 episodes），用于观察曲线和发现退化，不用于选模型；监控结果单独标注。
- $K_*$、超参数只在调试阶段（LIBERO-Spatial）用监控评测确定，正式实验前冻结。
- 主表按 suite 分列成功率与四 suite 平均；E1/E2 的 mean ± std 来自 3 个 PPO 训练 seed，E-1/E0 各单 checkpoint，不伪造 SFT 训练方差。
- 保存逐 suite、逐 task、逐初始状态、逐采样种子的结果，给出原始成功数/总数。

## 9. 每个实验跑多久：先给环境预算，不猜 GPU 天数

### 9.1 默认预算草案

正式实验在四个 suite 共 40 个任务上联合训练。原单 suite 草案为每 run 50 万物理步（每任务约 5 万步）；为保持每任务交互量相当，联合训练草案按 4 倍计：

| 阶段 | 数量 | 每次上限 | 总量 |
|---|---:|---:|---:|
| pilot（LIBERO-Spatial 1—2 个任务） | 最多 2 次 | 20,000 物理环境步 | 最多 40,000 |
| 最小正式版 E1（四 suite 联合） | 3 次 | 2,000,000 物理环境步 | 6,000,000 |
| 推荐版额外 E2 | 3 次 | 2,000,000 物理环境步 | 6,000,000 |
| **推荐版正式训练合计** | **6 次** | **2,000,000 / run** | **12,000,000** |

这些是**起步预算，不是“200 万步一定收敛”的承诺**。在 pilot 后按吞吐和学习信号统一调整单 run 预算，正式实验启动前冻结。不要只给效果较差的某一组额外训练到追上为止。

按任务均衡采样，记录每个 suite、每个任务获得的 episode 数与环境步数。LIBERO-10（长程）SFT 成功率通常最低，容易出现整批全失败、无学习信号，需单独监控其成功经验占比。

物理环境步、策略决策数、优化器 step 分别计数。8 步 chunk 的一次生成大约对应 8 个环境动作步，不能混称为一个“step”；episode 提前结束时按实际执行量计算。

### 9.2 评测开销也单独预算

以每 400,000 环境步做一次监控评测、每次 200 episodes 为例，一个 2,000,000 步 run 有 5 次：

- 推荐版训练中监控：$6\times5\times200=6{,}000$ episodes；
- E-1/E0 初始标准评测各 2,000，共 4,000 episodes（E0 结果供 E1/E2 共享）；
- 完整版最终测试中 E1/E2 共 $6\times2000=12{,}000$ episodes；
- 完整版本合计约 **22,000 episodes**；优先版本约 $3\times5\times200+4{,}000+3\times2{,}000=13{,}000$ episodes。

不含 pilot、$K$ 校准、SFT 训练中验证和可选推理消融。若 episode 平均实际执行 $\bar H$ 个物理步，环境工作量约为 $22{,}000\bar H$；LIBERO-10 episode 明显更长。原生 OpenVLA 与 DDVLA 的决策频率和生成开销可能不同，还要分别测模型推理时间。评测是不可忽略的成本。

### 9.3 如何从 pilot 估算 GPU-hours

**CPU 渲染吞吐实测（2026-11-02，`scripts/bench/bench_libero_cpu_render.py`，OSMesa，LIBERO-Spatial 任务 0，2 相机 256×256，零动作，原始结果 `logs/bench_cpu_render_sweep.jsonl`）：** 单环境纯物理 15.5 ms/步，带渲染 280 ms/步（`LP_NUM_THREADS=1`），渲染占九成以上。多进程总吞吐最高的是 96 进程 × `LP_NUM_THREADS=1`：每步都渲染 232 步/秒，每 8 步渲染一次（即只在决策步渲染）1281 步/秒，快 5.5 倍；192 进程反而下降（每步渲染 176，跳帧 942）。按四 suite 2,000 episodes、每个 episode 都跑满上限（220/280/300/520 步，加 10 步 settle）的最坏情况约 68 万物理步估算，仅仿真部分约 9 分钟（跳帧）对 49 分钟（每步渲染），尚不含模型推理与 reset（约 2.2 s/次）。评测与 rollout 默认开启 `skip_intermediate_renders`、成功即停、按 suite 设步数上限。

先量出单 run 的：模型加载时间、环境吞吐、采样时长、更新时长、评测时长与显存峰值。整体持续吞吐若为 $q$ 物理步/秒，可先粗估：

$$
T_{\rm train}\approx N_{\rm env\ steps}/q,
\qquad
\text{GPU-hours}=\sum_g T_g/3600.
$$

确保 $q$ 包含 PPO 更新等待，不要用纯环境仿真的峰值步频代替端到端吞吐。多 GPU 并行可能缩短墙钟，但不自动降低 GPU-hours。

2026-11-02 起使用的新 notebook：8 × H200（141GB），驱动 570.195，192 核，2TB 内存，全部空闲。资源快照不是后续训练资源承诺；每次开跑前再确认可用设备。

## 10. 实施阶段与阶段门槛

| 阶段 | 工作 | 必须通过的门槛 | 产物 |
|---|---|---|---|
| P0：依赖与模型确认 | 按 §4.3 建立环境 A/B/C，固定 RLinf、DDVLA、LIBERO revisions，确认 checkpoint 与数据；GPU 冒烟（环境 B 官方 OFT GRPO 短程、环境 A DDVLA SFT 短程） | 权重、预处理、动作归一化一致；suite 能正常启动 | 依赖清单、模型指纹、冒烟日志 |
| P1：两条 SFT 分支 | OpenVLA-OFT（离散 token）SFT 与 DDVLA SFT 各准备一个 checkpoint | 数据、基础权重可追踪，任务上存在可重复的成功 | E-1/E0 checkpoint、配方差异表、四 suite 标准评测与视频 |
| P2：概率与数据接口 | 路径记录、teacher-forced 重算、value 接口 | ratio 一致性、mask、padding、末端状态测试通过 | 模型适配器及单元测试 |
| P3：PPO 小闭环 | 1—2 个任务上短程 rollout/update/save/resume | 参数确实更新，采样/学习同步正确；无持续数值异常 | pilot 日志与成本报告 |
| P4：主实验 | 固定四 suite 共 40 任务的联合配置，完成 E1 | 3 个 seed，按预算与 §8 评测协议完成 | 主结果、曲线、成本表 |
| P5：方法消融（可选） | 预算允许再完成 E2 | 除生成项范围外条件一致 | 3 个 seed 的消融表 |
| P6：整理 | 统一 test、挑选有代表性的成功/失败视频、写报告 | 结果可追踪至配置和 checkpoint | README、实验报告、演示材料 |

阶段以验收推进，不以“第几周必须成功”为依据。SFT checkpoint 的可用性和生成重算的兼容性是前期最大不确定项。

正式运行顺序建议：**先准备 E-1/E0，再完成 E1/42、E1/123、E1/2026；预算允许时追加 E2 的三个 run**。如果早期正式 run 暴露必须修改算法或配置的错误，修复后按新冻结版本重跑受影响实验，旧 run 只保留为开发记录。

## 11. 关键测试：小成本排除大问题

### 11.1 采样与概率一致性

- **零更新检查：**同一权重、观测、保存路径、温度和词表约束下，重算 log-prob 与 rollout 记录一致，ratio 接近 1。
- **有效位置检查：**仅统计指定步骤和位置，padding 不影响结果；最后一步为空要显式处理。
- **小模型枚举：**在参数无关调度的玩具离散模型上，枚举验证路径概率和采样频率；这验证工具，不等于证明真实置信度调度 surrogate 精确。
- **batch 一致性：**同一个样本单独计算与在 padding batch 中计算相符。
- **采样分布检查：**temperature、合法动作 token 范围、top-k/top-p 与重算一致；第一版避免额外截断采样，减少支持集变化。
- **梯度检查：**旧 log-prob detach，新 log-prob 有梯度；有效 LoRA/value 参数更新，冻结参数不更新。

数值容差通过 FP32 小算例确定，再为混合精度实测设置；不把大误差笼统归咎于 BF16。

### 11.2 value、时间与奖励

- 修改当前已采样动作但保持观测输入不变，不应影响定义为 $V(o)$ 的估计；排除动作泄漏。
- 人工短轨迹验证 discounted chunk reward、TD 与 GAE。
- 分别测试成功终止、失败终止、time-limit 与 rollout 截断；禁止跨 reset bootstrap。
- 成功奖励在 episode 中只给一次，SR 由环境成功标志统计。

### 11.3 模型保存与恢复

- 保存 actor、LoRA、value head、优化器、scheduler、step 计数与随机状态。
- 验证重新加载后动作输出和 log-prob 没有额外漂移。
- 明确恢复粒度是 episode 边界还是任意 rollout 中间。若不能恢复完整模拟器状态，不承诺逐步 bitwise 相同的中断续训。

## 12. 初始超参数建议：用于 pilot，不是最终配方

默认对齐 dVLA-RL 附录 C 表 4 的 LIBERO 设置；与之不同的项单独标出原因。

| 项目 | 候选 | 来源 / 说明 |
|---|---|---|
| 生成步数 $K$ | 2 | dVLA-RL；DDVLA 原生为 12 |
| chunk 长度 | 8（56 个 token） | **与 dVLA-RL 不同**（其为 16）：沿用 DDVLA 配方，改 16 需要重新 SFT |
| 解码 | 置信度 Gumbel-TopK + cosine，无 remask | §3.1 |
| 采样支持集 | 配置开关，默认只在 256 个动作 bin 上 | §3.1；在 E0 正式评测前冻结 |
| LoRA rank | 32 | DDVLA |
| actor / value learning rate | $3\times10^{-5}$ / $2\times10^{-3}$ | dVLA-RL |
| AdamW | $\beta=(0.9,0.95)$，$\epsilon=10^{-8}$，weight decay 0.01，梯度裁剪 1.0 | dVLA-RL |
| PPO clip / value clip | 0.2 / 0.2，对称 | dVLA-RL；不叠加非对称或 dual clip |
| PPO 更新轮数 | 1 | dVLA-RL |
| critic warm-up | 50 步 | dVLA-RL |
| $\gamma,\lambda$ | 0.99 / 0.95 | dVLA-RL；按 §5.5 的物理步折扣口径实现 |
| 优势 | GAE，归一化 | dVLA-RL |
| reward / log-prob 粒度 | chunk 级 | dVLA-RL；log-prob 按 §5.3 路径聚合 |
| 每步 rollout 轨迹数 / global batch / micro batch | 512 / 512 / 8 | dVLA-RL；pilot 先用 16—64 个并行环境，按测得显存与吞吐放大 |
| 最大步数 | Spatial 256，Object 320，Goal 320，Long 512 | dVLA-RL 表 5；评测与训练同一上限 |
| 精度 / 图像 | bf16，2 相机 + proprio | dVLA-RL 为 256×256；DDVLA 输入为 224×224，沿用 DDVLA |
| 额外熵与 SFT 混合 loss | 不加 | 与 dVLA-RL 一致 |

只允许最多两轮预先记录的 pilot 配方尝试，不做自动大网格。正式配置冻结后，3 个 seed 都用同一份参数。

如果 DDVLA SFT 已接近满分，优先确认评测有没有饱和；可以在正式 RL 前预先定义少演示 SFT 设置。此时 E-1/E0 使用同一演示子集，E1/E2 共享 E0 起点，并如实记录“低数据起点”，不人为破坏 baseline。

## 13. 可选实验：优先不新增训练

### O1：推理步数与延迟

对 E0 和 E1 的 checkpoint 分别测 $K\in\{2,4,12\}$ 中可支持的设置，使用监控评测子集（§8.3），记录成功率和生成延迟。主表始终保持冻结的 $K_*$。

这用于描述速度—效果权衡，不代表不同 $K$ 都接受了同样的 PPO 优化。若只测 E1 的一个 seed，明确标为探索性结果；不能用最好 seed 代表总体。

### O2：更多独立评测

如果 E1/E0 或 E1/E2 差异小，优先增加测试可靠性，再考虑新增算法组。重复随机推理的随机种子与训练 seed 分开记录。

### 暂不安排的训练消融

不额外跑 GRPO、多个模型尺寸、不同 LoRA rank、多个 chunk 长度、reward shaping、mask 信用或多种解码调度。这些均会扩大变量数量，与当前简历工程项目目标不匹配。

## 14. 需要生成的结果与交付物

### 14.1 一张主表

| 方法 | SFT 指纹 | PPO 训练环境步数 | Test SR 与统计口径 | 相对 E0 提升（百分点） | GPU-hours | 峰值显存 |
|---|---|---:|---|---|---:|---:|
| E-1：OpenVLA-OFT（离散 token）+ SFT | 独立 SFT 指纹，待填 | 0 | 单 SFT checkpoint，报告成功数/总数 | 方案参照，不作 RL 增益 | SFT/评测分列 | 待填 |
| E0：DDVLA + SFT | 待填 | 0 | 单 SFT checkpoint，报告成功数/总数 | — | SFT/评测分列 | 待填 |
| E1：Path PPO | 同 E0 | 2,000,000 / seed，或冻结后的预算 | 待填 | 待填 | 待填 | 待填 |
| E2：Last-step PPO（可选） | 同 E0 | 同 E1 | 待填 | 待填 | 待填 | 待填 |

当前表格只是模板，没有实测结果。E1/E2 报告 3 个 PPO seed 的 mean ± std，E-1/E0 各为单 SFT checkpoint。`提升百分点` 与 `相对提升百分比` 不混用。另附相机数、本体状态、预测/执行 chunk 长度、决策频率、SFT 样本曝光量与 GPU-hours 的配方表，限制跨模型结果的归因。

### 14.2 三张必要图

1. **监控评测 SR vs 累计物理环境步数（按 suite 分面）：**E1/E2 的 3 个 seed 曲线与平均趋势，E0 水平线；E-1 可作注明配方不同的参考线。
2. **逐 suite、逐任务测试对照：**40 个任务的 E-1/E0/E1 成功数或成功率，预算允许再加 E2，暴露提升集中在哪些 suite 和任务。
3. **训练健康与成本：**ratio 分位数、clip fraction、value 指标、rollout/update 耗时。可用一个多面板图，不追求花哨。

### 14.3 工程目录

项目仓库为 `/mnt/workspace/data/jiangxu/ddvla-ppo/`（2026-11-02 建立 git），实际目录与各目录用途见仓库根目录 `README.md`。代码部分按下面的规划逐步填充；RLinf 与 third_party 是独立的上游仓库，不进本仓库 git。

```text
ddvla-ppo/
├── README.md
├── src/ddvla_ppo/
│   ├── register.py          # RLinf 扩展注册
│   ├── policy.py            # rollout / forward 适配
│   ├── decoding.py          # 轨迹与生成位置记录
│   ├── objectives.py        # path 与 last-step 目标
│   └── value.py             # 观测价值头
├── configs/                 # 固定的 suite 和实验组设置
├── tests/                   # 概率、时间、奖励、保存恢复检查
├── scripts/{setup,smoke,launch}/
├── docs/                    # 方案、笔记、实验报告
└── runs/                    # 每次运行输出（不进 git）：指标、曲线、checkpoint、视频
```

不把模型权重、完整数据集、大量视频提交到代码仓库；报告保存下载标识、路径与 hash。依赖若有修改，保存相应补丁及上游 commit，避免一个无法解释来源的大 fork。

## 15. 停止与调整条件

| 现象 | 优先动作 |
|---|---|
| 兼容 SFT checkpoint 未确认 | 先完成 SFT 与动作评测，不启动 PPO |
| 参数未更新，重算 ratio 却明显漂移 | 查温度、mask、attention、图像增强、dtype 与缓存，不调 PPO 掩盖 |
| SFT 几乎全失败 | 查预处理与动作解码；必要时补 SFT，不期待 critic 自动救活 |
| SFT 已接近测试上限 | 记录饱和限制，在冻结实验前明确项目展示重点 |
| rollout 有成功但 value 持续异常 | 查终止/截断与 value 输入，再调整 critic 训练 |
| PPO 快速掉点或 ratio 溢出 | 检查聚合层级、log-prob 一致性及更新幅度 |
| pilot 成本超预算 | 减少并行/更新 batch 或改用更合理 $K_*$；统一冻结后再正式跑 |
| 正式某 seed 差 | 如实保留，分析原因，不删除后只报最好 seed |

“PPO 比 GRPO 更适合当前项目”是范围和工程选择，不在报告中扩写成所有 VLA 上的普遍优劣结论。

## 16. 简历与面试可以怎样描述

完成实现、但尚无稳定提升时，可以描述实际工程成果：

> 基于 OpenVLA 系离散扩散 VLA，开发 RLinf 自定义模型适配器，接入去噪轨迹缓存、token 生成概率重算、观测价值估计与 PPO 后训练；在 LIBERO 四个 suite 上建立联合训练、标准评测及 checkpoint 恢复流程。

完成实验后，再追加真实数字：

> 建立 OpenVLA-OFT SFT、DDVLA SFT 与 DDVLA PPO 在 LIBERO 四 suite 上的对照；在固定 DDVLA SFT 起点及交互预算下，完成 3 个 PPO 训练 seed 的实验，suite 测试成功率由 X 提升至 Y，并报告 GPU-hours 与推理延迟。若完成 E2，再描述去噪步骤目标消融。

X、Y 和成本必须来自最终记录。若实验没有改善，写实现与诊断结论，不编造效果，不称“首个”，不称完全复现 dVLA-RL。

## 17. 依据与需要继续核验的事项

| 编号 | 资料 | 本计划依据 |
|---|---|---|
| R1 | dVLA-RL，`https://arxiv.org/html/2606.23623` | MM-ACT 骨干、路径 token 生成项替代目标、PPO、稀疏成功奖励；本项目是方法迁移 |
| R2 | DDVLA，`https://github.com/Liang-ZX/DiscreteDiffusionVLA`；论文 `https://arxiv.org/abs/2508.20072` | OpenVLA/OpenVLA-OFT 实现关系、LoRA、LIBERO 微调与评测；以实际分支和 commit 为准 |
| R3 | RLinf，`https://github.com/RLinf/RLinf`；`docs/source-zh/rst_source/extending/new_model_fsdp.rst` | 外部模型注册、rollout 缓存与训练重算接口 |
| R4 | LIBERO，`https://github.com/Lifelong-Robot-Learning/LIBERO` | suite/任务定义、初始化状态和评测环境 |
| R5 | OpenVLA，`https://github.com/openvla/openvla` | 原生模型与 LIBERO 评测说明；仅作背景数字引用 |

2026-10-30 起固定使用的版本（2026-10-29 的初版核对基于 RLinf `fab7f407`，此后改用当前版本）：

| 代码 | 来源 | 固定 revision |
|---|---|---|
| RLinf | `https://github.com/RLinf/RLinf` `main` | `c50c60b475654a71533e9c5bacf13ef899a10104` |
| DDVLA | `https://github.com/Liang-ZX/DiscreteDiffusionVLA` `libero` 分支 | `d2efbc467c4669b7918935cab1506afe8cee3662` |
| LIBERO | `https://github.com/Lifelong-Robot-Learning/LIBERO` | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |

后续不自动跟随上游主分支；需要升级时整体重新核对并记录。实际 checkpoint 与各环境的依赖清单（`uv pip freeze`）需要一起锁定。

仍未被本计划视为已完成的事项：兼容 DDVLA checkpoint 的可用性与复现成功率、初始状态实际数量与划分、K=4 的实际质量、RLinf 数据维度接入、可用 GPU 时段、端到端吞吐和总 GPU-hours。

本项目优先交付范围是：**LIBERO 四 suite 联合训练（调试用 Spatial）、两条 SFT 分支、三组设置、三次 PPO 训练；可选追加最后一步目标消融，扩展为四组设置、六次 PPO 训练。**
