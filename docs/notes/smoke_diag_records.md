# 冒烟与诊断记录（产物已清理，2026-11-05 与 2026-11-12）

这些运行只用于验证或排查，结论都已写进本文和其他 notes。运行目录、checkpoint、KL 逐 mini-batch 记录、日志已于 2026-11-05 删除，以下数字是删除前从中抄出的。2026-11-12 又做了一次清理：`runs/diag` 与 `runs/ab_parity` 全部删除，旧 PPO run（含 E1 run1/run2、LIBERO-10）及其评测也删了；现在 `runs/` 下只剩两个 PPO run、两个 SFT run 和 SFT 相关的评测结果（见 roadmap §3.6）。
KL 汇总口径：`runs/diag/kltrace-*` 中每个 mini-batch 跨 8 卡、跳过全被 mask 的 micro-batch 求平均。`mb k` 表示本训练步第 k 次参数更新之前（mb0 之前没有更新过）。

## 1. DDVLA Spatial 全量 PPO 冒烟（2026-11-05，起点 E0 5k，lr 5e-6，64 env × 8 轮，每步 4 次更新）

| 运行名（`runs/` 下，已删） | 配置 | 目的 |
|---|---|---|
| `libero_spatial_ppo_ddvla-20261105-171225`（experiment `spatial_smoke`） | commit ed01ab5：bf16 主权重，value 未 detach，critic 预热 0，第 2 步存盘 | 同步一致性、显存、耗时、全量 checkpoint 存/读 |
| `libero_spatial_ppo_ddvla-20261105-181401`（`spatial_smoke2_detach`） | + `detach_critic_input`（89becae），只跑 1 步 | detach 对 KL 的影响 |
| `libero_spatial_ppo_ddvla-20261105-183913`（`spatial_smoke3_fp32`） | + fp32 主权重、`lr_warmup_steps=4`（0adeeea） | **启动后挂掉**，原因见下 |
| `libero_spatial_ppo_ddvla-20261105-185031`（`spatial_smoke3_fp32` 重跑） | 同上，训练用私有 Ray（2f4b567） | fp32 路径、lr 预热 |

**逐 mini-batch 的 |ratio−1|（clip 比例）**

| | 第 1 步 mb0 | mb1 | mb2 | mb3 | 第 2 步 mb0 | mb1 | mb2 | mb3 |
|---|---|---|---|---|---|---|---|---|
| smoke1（bf16，未 detach） | **0** | 0.524（46%） | 0.478（51%） | 0.414（51%） | **0** | 0.146（18%） | 0.179（26%） | 0.208（32%） |
| smoke2（bf16，detach） | **0** | 0.456（43%） | 0.405（48%） | 0.379（51%） | — | — | — | — |
| smoke3（fp32，detach，lr 预热 4） | 0 | 0 | 0 | 0 | 0 | 0.107（8%） | 0.136（15%） | 0.160（20%） |

**结论**
- **rollout 与 actor 一致**：每一步的 mb0 都精确为 0。smoke1 第 2 步的 mb0 发生在一次全量更新和权重同步之后，说明同步没有误差（bf16 主权重）。fp32 主权重下同步后是否仍为 0，smoke3 没有验证到（它第 1 步 lr 为 0，没有真正更新），留给正式 run1 第 3 步 mb0 检查。
- **一次更新就太猛，主因是 Adam 的第一步**：Adam 第一步 m̂/√v̂ = sign(g)，每个参数恰好走 lr。证据：
  - smoke1 同样 5e-6，第 1 步第 1 次更新是 0.52，第 2 步（已更新 4 次）只有 0.15；
  - smoke3 的 lr 是 1/4（1.25e-6），第 1 次更新 0.107，换算回满 lr 约 0.43，说明步长与 lr 成正比。
- **detach 只降了约 12%**（0.52 → 0.46，grad_norm 37.6 → 33.8），不是 KL 大的主因；但和官方 π0 对齐、方向正确，保留。
- **bf16 主权重吞掉了大部分更新**：smoke1 第 2 步 checkpoint 与 E0 5k 逐模块对比（`scripts/diag/ckpt_diff.py`），8 次更新后元素改变的比例只有：

  | 模块 | 改变比例 |
  |---|---|
  | 视觉塔 | 5.19% |
  | Llama 第 0–7 层 | 7.38% |
  | Llama 第 8–15 层 | 7.01% |
  | Llama 第 16–23 层 | 6.74% |
  | Llama 第 24–31 层 | 6.51% |
  | projector | 10.64% |
  | embed / lm_head | 0.05–0.07% |

  所有模块都变了，确认是全量训练；但 |w| 大于约 1e-3 的权重，5e-6 的更新会被舍入掉。改成 fp32 主权重（`actor.model.precision: fp32`），计算仍为 bf16。
- **RLinf 的两种预热计数单位不同**：
  - critic 预热按**优化步**计（`fsdp_model_manager.optimizer_steps`）；
  - lr 预热按**训练步**计：scheduler 每个训练步才 step 一次（`embodied_fsdp_actor_worker.py:695`），系数为 step/W，所以第 1 个训练步的 lr 为 0，actor 和 value head 都不学（smoke3 第 1 步全是 0 的原因）。
- **smoke3 第一次挂掉的原因**：它启动时，评测的私有 Ray 集群还在运行，RLinf 的 `ray.init(address="auto")` 连上了那个集群（日志 "Connecting to existing Ray cluster"）；评测结束清理自己的 Ray 时，训练跟着挂了。修复：训练也用私有 Ray（`launch.sh` 设 `DDVLA_RAY_TMPDIR`，commit 2f4b567）。
- **耗时和显存**（8×H200）：

  | | bf16 主权重 | fp32 主权重 |
  |---|---|---|
  | rollout | 477–497 s | — |
  | 训练（4 次更新） | 402 s | 409 s |
  | 权重同步 | 26 s | 49 s |
  | 显存（每卡） | 50–54 GB | 71 GB |
  | checkpoint | 57 GB（含 15 GB `full_weights.pt` 和 DCP 优化器状态） | — |

- **全量 checkpoint 能被评测读取**：`PPO_LORA_RANK=0 eval_libero.sh` 能正常加载。

**评测噪声**（Spatial，500 局，温度 1.0；结果目录保留在 `runs/eval/`，smoke1 checkpoint 的三次评测目录已删）

| | 第 1 次 | 第 2 次 | 第 3 次 | 平均（1500 局） |
|---|---|---|---|---|
| E0 5k（`E0-sweep-spatial-5k`、`E0-5k-spatial-rep2/3`） | 83.6 | 84.4 | 84.2 | 84.1 |
| smoke1 第 2 步 checkpoint（`smoke1-fullckpt-step2`、`-rep2/3`，已删） | 86.2 | 84.2 | 85.0 | 85.1 |

- 同一 checkpoint 单次评测相差可达 2 个点，单个任务更大（E0 5k 任务 9：34 / 42 / 40）。差几个点的结论要用多次评测或更多局数。
- **E0 5k 贪心评测只有 59.2%**（`runs/eval/E0-5k-spatial-greedy`，`TEMP=0 CHOICE_TEMP=0`），比温度 1.0 采样低 25 个点。50k 时两者相同。所以评测必须用温度 1.0；RL 训练中要盯熵，策略变得过于确定时可能落入贪心的失败模式。

## 2. 更早的冒烟与诊断（产物同日删除）

| 运行名 | 日期 | 内容与结论 | 记录在 |
|---|---|---|---|
| `libero_spatial_ppo_ddvla_pilot-20261102-191127`、日志 `p3_pilot*`、`p3_resume*` | 11-02 | P3 pilot：bf16 下矩阵乘结果随 batch 大小变化，`micro_batch_size` 必须等于 rollout 每次推理的 batch（不等时 approx_kl 0.22，相等时为 0） | backlog 第 22 条；`ppo_training_explained.md` §3.8 |
| `diag_oft_lora_sync-20261102-*`（4 个）、日志 `diag_oft_lora_sync*`、`diag_sync_dump_launcher.log` | 11-02 | RLinf `openvla_oft` + LoRA 的权重同步诊断（其中一个关掉了 delta 编码作对照）：日志中 approx_kl 全为 0；配合同步转储逐参数比对，同步后权重逐位相等 | backlog 第 22 条 |
| `libero4_ppo_ddvla-20261104-200514`、日志 `e1_smoke.log` | 11-04 | E1 冒烟：约 182 s/步。当时在 critic 预热期间看到 approx_kl=0，事后确认这个检查无效（预热期 actor 冻结） | 本文 §1；memory |
| `libero4_ppo_ddvla-20261105-143022`（`diag_kl_sync`）、`runs/diag/kl-sync-1430`（1.4 GB 权重转储）、日志 `diag_kl*` | 11-05 | 关掉预热跑 3 步，每次同步时转储 actor 与 rollout 两边的 LoRA 权重，用来区分“同步出错”和“更新本身太猛”；结论是没有同步 bug，KL 来自更新本身（随后的 KL 记录也显示 mb0 的 ratio 精确为 1） | roadmap §1 |
| `libero4_ppo_ddvla-20261105-150704`（`diag_kltrace_lora`）、`runs/diag/kltrace-lora-1507`、日志 `diag_kltrace*` | 11-05 | 逐 micro-batch 的 KL 记录：mb0 的 ratio 精确为 1；**一次** LoRA 更新（约 170 个有效决策）就把 \|ratio−1\| 推到约 0.3 | roadmap §1；commit 4f183c9 |
| `libero4_ppo_ddvla-20261105-144953`（`diag_full_ft`） | 11-05 | 全量、lr 1e-5、64 条轨迹/步，3 步：approx_kl 0.384 / 0.121 / 0.115，grad_norm 287 / 244 / 216，同步 18–60 s。**日志 `logs/diag_full.log` 保留**（配置注释引用了它） | roadmap §2 |
| `runs/eval/speed-*`（5 个）、日志 `speed_*` | 11-04 | 评测提速对照（96 env 基线、settle、调度、两段流水、192 env） | `eval_speed.md` |
| `runs/eval/E0-sweep-spatial-{10k,20k,25k}` | 11-05 | 扫描中途失败或被取消（HF 动态模块缓存竞争），没有结果。已出结果的保留：5k 83.6%，**15k 95.4%，30k 97.2%** | roadmap §3.1 |

保留不删（2026-11-12 清理后）：
- 两个 PPO run：`runs/libero_spatial_ppo_ddvla-20261110-124056`（好 SFT 起点到 step 32）和 `...-20261111-054323`（弱 SFT 起点 96 epoch，checkpoint 精简到 40/48/64/80/96）；
- 所有 SFT 产物（`runs/sft/`）；
- SFT 相关的评测结果，以及上面两个 run 的评测；本文其它引用的运行目录、`runs/diag/kltrace-*`、`runs/ab_parity` 均已于 2026-11-12 删除，结论只保留在文档里。
