# E1（四 suite 联合 PPO）配置对照与待办（2026-11-04）

起点：E0 50k（`runs/sft/E0-ddvla-libero4-20261103-1435/...--50000_chkpt`），K=2、只在动作 bin 上采样（`eval_matrix_e0.md`）。
现有 PPO 配置只有 pilot：`configs/libero_spatial_ppo_ddvla_pilot.yaml`（Spatial 任务 0、1，未训练权重，16 环境）。

## 超参数：pilot 配置 vs 方案 §12（dVLA-RL 附录 C）

| 项 | dVLA-RL / 方案 | pilot 现值 | E1 打算 |
|---|---|---|---|
| K / 词表 | 2 / 动作 bin | 2 / bins | 同 |
| chunk | 16（我们 8，沿用 DDVLA） | 8 | 8 |
| actor / value lr | 3e-5 / 2e-3 | 同 | 同 |
| AdamW β、eps、wd、梯度裁剪 | (0.9,0.95)、1e-8、0.01、1.0 | 同 | 同 |
| clip / value clip | 0.2 / 0.2 对称 | 0.2 / 0.2（`clip_ratio_c: 3.0` 为 dual clip 下界） | 去掉 dual clip 或确认 RLinf 在 actor_critic 下不启用 |
| PPO epoch | 1 | 未显式设 | 显式设 1 |
| critic warm-up | 50 步 | 0（pilot 故意关） | 50 |
| γ / λ | 0.99 / 0.95 | 同 | 同 |
| 优势 | GAE + 归一化 | 同 | 同 |
| reward / logprob 粒度 | chunk 级 | chunk 级 | 同 |
| 每步 rollout / global batch | 512 条 / 512 | 16 环境 × 256 步 / 8 = 512 决策 | 见下“规模” |
| micro batch | 8 | 4（= 每个 rollout worker 的环境数，bf16 一致性要求） | = 每 worker 环境数 |
| 最大步数 | 256 / 320 / 320 / 512 | 256（单 suite） | **按 suite 分开**，见缺口 2 |
| 熵 / SFT 混合 loss | 不加 | 0 | 0 |
| `center_crop` | — | True | **改 False**：SFT 未做随机裁剪，评测也是 False |
| 模型路径 | E0 | 未训练的 ab_parity 权重 | E0 50k |
| GPU | — | 4–7 | 0–7（已给我们） |

## 缺口（要写代码）

1. **四 suite 同时训练。** RLinf 的 LIBERO 环境一次只认一个 `task_suite_name`。可用 RLinf 自带的 `libero_130`（全部
   130 个任务合成一个 suite），用 `task_id_filter` 选出我们的 40 个：spatial 0–9、object 10–19、goal 20–29、
   libero_10 120–129（已核对任务顺序，各任务 50 个初始状态）。
2. **按 suite 的步数上限。** `max_episode_steps` 是一个标量；需在环境扩展里按每个环境当前任务所属 suite 截断
   （256/320/320/512），`max_steps_per_rollout_epoch` 取 512 的倍数。
3. **按 suite 反归一化**（backlog 第 15 条）。策略里只有一个 `unnorm_key`。40 个任务描述两两不同（已核对），
   checkpoint 的 `dataset_statistics.json` 有四个 suite 的统计量，所以可以在策略里按任务描述查 suite，逐样本选
   动作反归一化与 proprio 归一化的统计量。rollout 与 actor 重算都只用观测，不受影响。
4. **任务均衡采样**（方案 §9.1）：训练用随机初始状态时，确认 40 个任务被均匀采到，并按 suite / 任务记录 episode 数与环境步数。

## 规模与预算

- 方案 §9.1：每个正式 run 200 万物理环境步，3 个 seed。
- dVLA-RL 每步 512 条 rollout。我们按决策数计：环境数 N、上限 512 步、chunk 8 时，一轮 rollout 最多 N×64 个决策。
  64 环境 → 每轮约 4096 个决策上限（实际因成功即停更少），可按 512 一组切成多个 mini-batch 或只取 512；
  这一点要先和 dVLA-RL 的 “512 条 rollout” 口径对齐（是 512 条轨迹还是 512 个决策）。
- 用户 2026-11-02 定过环境数 64，接受慢一点。

## 评测提速能否用于 rollout（`eval_speed.md`）

- 可用：开局等待不渲染（`FAST_SETTLE`）、软重置（`HARD_RESET=False`）、两批流水（`PIPE_STAGES=2`）。
  流水下每个 rollout worker 一次前向的 batch 变成一半，`micro_batch_size` 要跟着改成一半（bf16 一致性）。
- 不可用：`FAST_SCHED`（空转跳过、同任务优先）只限评测。
- 用前要过零更新检查：参数不变时 rollout 与 actor 重算的 log-prob 一致（approx_kl = 0）。

## 建议顺序

1. 写缺口 1–3（环境与策略扩展）+ CPU 单测。
2. 新配置 `configs/libero4_ppo_ddvla.yaml`；冒烟 2 个 global step：零更新检查、显存、每轮 rollout / 更新 / 同步耗时。
3. 按冒烟吞吐算 200 万步要多久，再定环境数和 mini-batch 切法，冻结配置后开正式 E1。
