# 训练流程说明：数据、归一化、8 卡分工、value 与 PPO 细节（2026-11-04）

对应代码：SFT 用 `third_party/DiscreteDiffusionVLA/vla-scripts/finetune.py`（经 `scripts/launch/sft_libero4.sh`）；
PPO 用 RLinf（`configs/libero4_ppo_ddvla.yaml`，策略 `src/ddvla_ppo/policy.py`）。文中 RLinf 行为都对照过源码，
文件位置写在括号里。**带 ⚠ 的是核对时发现、尚未决定的问题**，汇总在文末。

---

## 1. SFT 阶段（E-1、E0）：离线数据

### 1.1 读取

- 数据：RLDS 格式 `data/modified_libero_rlds/libero_4_task_suites_no_noops`，四个 suite 各 500 条演示合在一起，去掉了不动的帧。
- DDVLA 用 TensorFlow 数据管线读，大缓冲区随机打乱；一个样本是某条演示的某一帧：
  - 第三人称图 + 手腕图（两张）；
  - 任务指令；
  - 当前 proprio，8 维（末端位置 3、姿态 3、夹爪 2）；
  - 从这一帧起往后 8 步的动作（8×7）。
- 不做图像增强（`--image_aug False`），所以评测和 PPO 都不做 center crop。
- 总 batch 64（E-1 4 卡×16，E0 8 卡×8），5 万步，学习率 5e-4，第 33333 步降为 0.1 倍。

### 1.2 归一化

- 训练前按 suite 统计动作和 proprio 每一维的 1% / 99% 分位数（q01、q99），存进 checkpoint 的
  `dataset_statistics.json`，**每个 suite 一份**（`libero_spatial_no_noops` 等四个键）。
- 动作：`x = 2·(a − q01)/(q99 − q01) − 1`，截断到 [−1, 1]。夹爪一维不归一化（mask=False），原值 0/1。
- proprio：同一公式，再经一个小 MLP 投影成一个 token。
- 四个 suite 各用自己的统计量：各 suite 动作范围不同，归一化后都落在 [−1, 1]。

### 1.3 离散化与输入序列

- [−1, 1] 等分 256 个 bin，每一维取最近的 bin，对应词表末尾 256 个 token；8 步 × 7 维 = 56 个动作 token。
- 序列：`[BOS] 图像 patch（两张） proprio token "In: What action should the robot take to <指令>?\nOut: " 56 个动作位置 [STOP]`。
- 注意力双向，动作 token 之间互相可见。
- E-1：动作位置输入全部置零，56 个位置都算交叉熵（OpenVLA-OFT 离散版）。
- E0：按 `mask_ratio = cos(π/2·t)`（t ~ U[0,1)）随机把一部分动作位置换成 `<mask>`，只在被 mask 的位置算交叉熵。
  只有约 8% 的样本是 56 个全 mask，其余是“已知一部分，补剩下的”。训练只做一次前向，没有多步去噪。

---

## 2. 推理 / 评测 / PPO rollout：反向走一遍

```
仿真观测 → 预处理 → 解码 56 个 token → 反离散化 → 反归一化 → 夹爪换成 LIBERO 约定 → 执行 8 步
```

- 预处理：两张 256×256 相机图缩放到 224 并标准化；proprio 用**该任务所属 suite** 的 q01/q99 归一化；指令填进同一 prompt 模板。
- 解码：从 56 个 `<mask>` 开始，K=2 轮揭开（每轮按置信度 + Gumbel 噪声选位置，cosine 调度），只在 256 个动作 bin 上按温度 1.0 采样。
- 反离散化：token → bin 编号 → bin 中心值（[−1, 1]）。
- 反归一化：`a = (x + 1)/2 · (q99 − q01) + q01`，用**该任务所属 suite** 的统计量。
- 夹爪：数据集 0 闭 / 1 开 → LIBERO +1 闭 / −1 开（先二值化再取反）。

**联合训练时的按 suite 选统计量**：评测每次只评一个 suite，用一个 `unnorm_key` 就够；PPO 一个 batch 里四个 suite 混在一起，
所以策略开了 `unnorm_by_task`：按任务描述查所属 suite（40 个任务描述两两不同），逐样本选统计量（`src/ddvla_ppo/libero_suites.py`）。
单测确认混合 batch 的每个样本与单独用该 suite 参数算出的结果逐位相同。

---

## 3. PPO 阶段：样本来自在线 rollout

### 3.1 环境与任务采样

- 环境用 RLinf 的 `libero_130`（全部任务合成一个 suite），`task_id_filter` 选出我们的 40 个任务
  （spatial 0–9、object 10–19、goal 20–29、libero_10 120–129）。
- 64 个环境，每轮每个环境从 2000 个 (任务, 初始状态) 里随机抽一个，所以各任务被抽到的概率相同。
- 每个环境一轮只跑一个 episode（`auto_reset: False`）：成功即停，否则到本 suite 的步数上限截断（256/320/320/512，
  由 `libero_suites.install_suite_limits` 按任务截断）。循环长度 512 步 = 64 个决策；先结束的环境之后的决策被 loss mask 掉。

### 3.2 rollout 时每个决策存什么

- 模型输入（已处理好的 `input_ids`、`pixel_values`、`proprio`）；
- 56 个动作 token 和每个位置在第几轮被揭开（`fixed_step`）；
- 旧策略下每个 token 的 log-prob（`prev_logprobs`）；
- critic 的 value（`prev_values`）；
- 奖励、`terminations`（成功）、`truncations`（超时）。

**归一化只在 rollout 端做一次**，actor 端直接用存下的模型输入，所以两端不会因为统计量选法不同而不一致。

### 3.3 奖励

- `reward_coef: 1.0`、`use_rel_reward: True`（`LiberoEnv._calc_step_reward`）：每步奖励 = 本步“成功指示 × 1”减去上一步的值。
  成功那一步得 +1，之后 episode 就结束了，所以整条 episode 的回报 = 是否成功（0 或 1）。没有步数惩罚。
- `reward_type: chunk_level`：一个 chunk（8 个物理步）内的奖励相加，作为这一个决策的奖励。

### 3.4 value 怎么算、怎么训

**网络**：value head 是一个 3 层 MLP（hidden → 512 → 128 → 1，GELU，RLinf `ValueHead`），接在 **第 1 轮去噪（56 个全 mask）
时第一个动作位置的最后一层隐状态** 上（dVLA-RL 算法 1 第 17 行的 $h^{(0)}$）。输出一个标量：`value_type: chunk_level`，
每个决策一个 value，估计“从这个观测开始，之后能拿到的折扣回报”，在我们的奖励下近似“最终成功的概率”。

- 它和策略共享整个 VLA 主干（LoRA 也共享），只有这个 MLP 是 value 专有的。
- 第 1 轮输入与具体采到的动作无关，所以 value 只依赖观测，是状态价值 $V(o)$。

**目标**：GAE 算出的 return，`returns = advantages + values`（见 3.6）。

**损失**（`compute_ppo_critic_loss`）：
- 误差用 Huber（`huber_delta: 10.0`；回报在 0–1 之间，实际等于平方损失的一半）；
- value clip 0.2：`V_clip = V_old + clamp(V − V_old, −0.2, 0.2)`，取 `max(huber(R − V), huber(R − V_clip))`，防止一次更新把 value 拉太远；
- 与策略损失相加，一起反向；value head 的学习率 2e-3，其余（LoRA）3e-5（`value_lr` 单独一个参数组）。

**critic 预热**（`critic_warmup_steps: 50`）：前 50 个**优化器步**，优化器里只放 value head 的参数，策略损失置 0；
满 50 步后重建优化器，放入全部可训参数。原因：起点的 value head 是随机初始化的，直接用它算优势会给策略很大的噪声梯度。
- 计数单位是优化器步，不是 rollout 轮数：每轮最多 4096 个决策、按 512 切 8 份，所以 50 步约 6–7 轮 rollout。

### 3.5 bootstrap 是什么

一个 episode 在第 $h$ 个决策后停下时，GAE 需要“之后还能拿多少回报”：

- **真正结束**（任务成功）：之后没有回报，记 0。
- **被截断**（时间到了，或者 rollout 批次截止，但任务本身没结束）：之后的回报未知，就用 value 网络对末端观测的估计
  $V(o_{h+1})$ 来代替——这就叫 **bootstrap**（用自己的估计去补自己的目标）。

RLinf 的 `bootstrap_type: standard` 意思是“成功不 bootstrap、截断才 bootstrap”。**但它只在 `auto_reset: True` 时起作用**
（`embodied_types.py:273`：`not auto_reset` 时直接返回原始奖励）。我们是 `auto_reset: False`，GAE 里
`dones = terminations | truncations`，所以 **⚠ 超时截断也被当成真正结束，value 目标记 0，不 bootstrap**。
配置注释写的“bootstrap only on truncation”与实际不符。

这在我们的设定下是否算错要定口径（方案 §5.5 也要求“time-limit 是任务终点还是外部截断要统一定义”）：
- 当作**任务终点**（现状）：LIBERO 评测本来就是“限定步数内成功才算”，超时 = 失败 = 0，目标与评测一致。
  代价是观测里没有剩余步数，同一个画面在第 10 步和第 250 步价值不同，value 会有混淆。
- 当作**外部截断**：要改成截断时 bootstrap，需改 RLinf 的 GAE 输入。
- 我倾向保持现状（当作任务终点），把注释改对并写进方案；需要你确认。

### 3.6 优势：GAE

`compute_gae_advantages_and_returns`，按决策（chunk）从后往前递推：

$$\delta_h = R_h + \gamma\,V(o_{h+1})\,(1-d_{h+1}) - V(o_h),\qquad \hat A_h = \delta_h + \gamma\lambda\,(1-d_{h+1})\,\hat A_{h+1}$$

- γ=0.99、λ=0.95；$d$ 是结束标志（含截断，见 3.5）。
- **⚠ 折扣是“每个决策 0.99”，不是“每个物理步 0.99”**：GAE 在决策序列上递推，一个决策 = 8 个物理步。方案 §5.5
  写的是按物理步折扣（$\Gamma_h=\gamma^{c_h}$，约 0.92/决策）。两种都可以，但必须选一种并记录。
  按决策 0.99 时，512 步（64 个决策）的末端折扣约 0.53；按物理步 0.99 时约 0.006，长任务的成功信号几乎传不回开头。
  dVLA-RL 是 chunk 级奖励，我倾向保持“每决策 0.99”，并把方案 §5.5 改成这个口径。
- 归一化：减均值除标准差（`normalize_advantages: True`），只统计未被 mask 的决策。
  **⚠ 每个 actor rank 各自归一化**（`safe_normalize` 里没有跨卡 all-reduce），每个 rank 只有约 8 个 episode，统计量噪声较大。

### 3.7 策略损失

- **路径 log-prob**：`logprob_type: chunk_level`，56 个 token 的 log-prob 相加 = 这个决策的 log-prob。
  actor 用存下的 `action_tokens` 和 `fixed_step` 重建每一轮的输入（哪些位置已固定、哪些还是 `<mask>`），重算一遍，得到新 log-prob。
  选位置时的 Gumbel-TopK 概率不计入（dVLA-RL 式 6 的 surrogate 做法）。
- **ratio** = exp(新 − 旧)；对称 clip 0.2：`loss = −min(ratio·A, clip(ratio, 0.8, 1.2)·A)`。
  已显式关掉 dual clip（RLinf 默认 `clip_ratio_c=3.0`，dVLA-RL 没有）。
- 不加熵奖励、不加 KL 惩罚、不混 SFT loss（与 dVLA-RL 一致）。
- 聚合：`token-mean`，在未被 mask 的决策上求平均。

### 3.8 一个训练步的节奏（E1 run1 的旧配置：64 环境 × 1 轮、global batch 512；现行配置见 3.9）

1. 权重同步（actor → rollout）；
2. rollout：64 个环境各跑一个 episode，最多 64×64 = 4096 个决策；
3. 轨迹交给 actor，算 GAE 和优势；
4. 打乱后按 `global_batch_size: 512` 切成最多 8 份，每份一个优化器步，`update_epoch: 1`（每份只用一次）；
5. 回到 1。

**零更新检查**：参数不变时，rollout 的旧 log-prob 和 actor 重算的新 log-prob 必须逐位相等（approx_kl = 0）。
前提是 `actor.micro_batch_size` 等于每个 rollout worker 一次推理的 batch（64 / 8 = 8）：bf16 的矩阵乘结果随 batch
大小变化，pilot 里两者不等时 approx_kl 达 0.22，相等时正好为 0。冒烟第一件事就是检查这个。

---

### 3.9 batch 与各种“次数”汇总（2026-11-05，现行 Spatial 全量配置 `configs/libero_spatial_ppo_ddvla.yaml`）

对照过源码：`rlinf/workers/actor/embodied_fsdp_actor_worker.py:91-101`（梯度累加数）、`:604-680`（打乱、切 mini-batch、
update_epoch 循环）；冒烟 KL 记录里每个 mini-batch 有 512 个 micro 条目（8 卡 × 64），与下面的算法一致。

**层级**

```
1 个训练步（RLinf 的 epoch / global_step；max_epochs、save_interval、EVERY 都数它）
├─ ① 权重同步 actor → 8 个 rollout worker（全量约 26 s）
├─ ② rollout（约 8 min）
│    └─ rollout_epoch = 8 轮（串行）
│         └─ 64 个环境并行，各跑 1 局（auto_reset False），每局 ≤ 256 环境步 = ≤ 32 个决策（chunk 8 步）
│              └─ 每个决策：每个 rollout worker 对自己的 8 个环境做一次 batch 推理（K=2 轮去噪 = 2 次前向）
│    → 64 × 8 = 512 条轨迹 = 512 × 32 = 16,384 个决策槽位（结束后的空位由 loss_mask 屏蔽，Spatial 约 40% 有效）
└─ ③ 训练（约 7 min）
     └─ update_epoch = 1 遍（每个样本只用一次）
          └─ 每卡在本卡数据内打乱，切成 mini-batch：全局 4096 个槽位 → 16,384 / 4096 = 4 个 mini-batch
               └─ 每个 mini-batch = 1 次参数更新（optimizer step）
                    └─ 每卡 4096 / 8 = 512 个槽位，切成 micro-batch（8 个）→ 每卡 64 次前向+反向，梯度累加后更新一次
```

**几种 batch**

| 名称 | 配置项 | 值 | 单位 | 作用 |
|---|---|---|---|---|
| 并行环境数 | `env.train.total_num_envs` | 64 | 环境 | 同时跑几局；均分给 8 个 rollout worker |
| rollout 前向 batch | 由环境数 / rollout worker 数 / `pipeline_stage_num` 决定 | 8 | 环境 | rollout 一次推理几个样本 |
| 每步轨迹数 | 环境数 × `rollout_epoch` | 512 | 轨迹 | 一步采多少数据（= dVLA-RL 的 “512 rollout trajectories per step”） |
| 每步槽位数 | 轨迹数 × 每局最多决策数 | 16,384 | 决策槽位 | 训练阶段的数据量（含被屏蔽的空位） |
| global batch | `actor.global_batch_size` | 4096 | 槽位（8 卡合计） | **一次参数更新用多少数据** |
| 每卡 batch | global / 卡数 | 512 | 槽位 | |
| micro batch | `actor.micro_batch_size` | 8 | 槽位 | 一次前向/反向放进显存的量，**只影响显存和速度，不影响数学结果** |

约束：
- **micro batch = rollout 前向 batch（8）**：bf16 矩阵乘的结果随 batch 大小变，两者相等时参数不变的情况下 rollout 与 actor 的
  log-prob 才逐位相等（ratio 精确为 1；2026-11-02 pilot 两者不等时 approx_kl 0.22）。所以每卡 512 个槽位只能切成 64 个 8，
  梯度累加 64 次，数学上等价于一次算 512 个。代价只是速度（小 batch 串行，训练阶段约 400 s）。想放大 micro 就得开
  `recompute_logprobs`（训练前用 actor 自己的 micro batch 重算旧 log-prob，多一遍前向；ddvla 尚未接）。
- global batch 能被 micro × 卡数（64）整除；每卡槽位数（2048）能被每卡 batch（512）整除。

**几种次数**

| 次数 | 算法 | 每训练步 | 用在哪 |
|---|---|---|---|
| 训练步 | — | 1 | `max_epochs`、`save_interval`、评测间隔 `EVERY` |
| rollout 轮数 | `rollout_epoch` | 8 | 决定轨迹数 |
| 实际环境步 | 512 局 × 平均局长 | 上限 131k，实际约 6.5 万 | 方案 §9 的物理步预算 |
| 有效决策 | 环境步 / 8 | 约 8 千 | 每个是一个 PPO 样本 |
| **参数更新（optimizer step）** | update_epoch × 槽位数 / global batch | 1 × 16,384 / 4096 = **4** | `critic_warmup_steps`、`lr_warmup_steps` **按它计数**；KL 记录里的 `minibatch` = 本步第几次更新 |
| 每次更新的前向+反向 | 每卡 batch / micro | 64（每卡） | 梯度累加 |

推论：critic 预热 16 = 前 4 个训练步；LIBERO-10 设 50、每步 8 次更新 = 6 个多训练步都在预热（已改）。同一训练步里，
第 1 个 mini-batch 前还没更新过，ratio 必须精确为 1（零更新检查）；第 2—4 个前已更新 1—3 次，ratio 逐渐偏离，PPO clip 管的就是这个。

**为什么是 4 次**：global batch 4096 沿用 LIBERO-10 配置。之前 global 512（每次更新约 64 条轨迹的数据）时，**一次**更新就把
|ratio−1| 推到约 0.3，于是改成每次更新用更多数据、每步更新更少次。dVLA-RL 的 “global batch 512” 没写单位，无法确认它每步更新几次。

**更新次数和单次步长是两回事**：mini-batch 1（只更新过 1 次）的 |ratio−1| 只反映**单次更新的步长**，与每步更新几次无关；更新次数
决定的是同一步内偏离怎么累积（mini-batch 2、3…）。单次步长由 学习率 × Adam 归一化后的方向 × 56 个 token 求和的路径 log-prob
对参数的敏感度 决定。Adam 第一步 m̂/√v̂ = sign(g)，每个参数恰好走 lr，与 batch 大小无关，所以减少更新次数、加大 batch 都不能
缩小第一步；能缩小的是 lr、lr 预热（让 v 先积累）、detach value 梯度。单次步长合适之后，才谈得上像官方 π0 那样每步多更新几次。

**与参考对照**

| | 我们 | RLinf 官方 π0 Spatial | dVLA-RL |
|---|---|---|---|
| 环境 × 轮数 = 轨迹/步 | 64 × 8 = 512 | 64 × 8 = 512 | 64 × 8 = 512 |
| 每局最多决策 | 256 / 8 = 32 | 240 / 5 = 48 | 256 / 16 = 16 |
| 槽位/步 | 16,384 | 24,576 | 8,192 |
| global batch | 4096 | 2048 | 512（单位未写） |
| update_epoch | 1 | 4 | 1 |
| 更新次数/步 | 4 | 12 × 4 = 48 | 16（按槽位）或 1（按轨迹） |
| micro batch | 8 | 128 | 8 |

---

## 4. 8 卡分工与通信

### 4.1 每张卡上的三个角色

`component_placement: actor,env,rollout: 0-7`：

| 角色 | 数量 | 职责 | 资源 |
|---|---|---|---|
| env worker | 每卡 1 个，共 8 | 管 8 个 LIBERO 仿真子进程（64 个环境均分） | CPU（物理 + OSMesa 渲染），几乎不占显存 |
| rollout worker | 每卡 1 个，共 8 | 一份完整模型（bf16 约 15 GB），对自己那 8 个环境推理、采样 | GPU |
| actor worker | 每卡 1 个，共 8 | FSDP 训练，参数 / 梯度 / 优化器状态切 8 份 | GPU，训练时显存最大 |

rollout 和 actor 错开使用 GPU，`enable_offload: True`：一方工作时另一方挪到 CPU。全部由 driver（`embodied_runner`）通过 Ray 调度。

### 4.2 一个训练步里的数据流

1. **权重同步**：actor rank 0 汇总完整权重，广播给 8 个 rollout worker（`sync_model_to_rollout`）；
   `patch_syncer` 只发与上次的差值。
2. **rollout**：第 i 个 env worker 和第 i 个 rollout worker 配对，经 Ray channel 每个 chunk 来回一次
   （观测 → 动作）。8 对之间互不通信。每张卡上的任务是混合的，不是一张卡一个 suite。
3. **交轨迹**：rollout i 把 8 个环境的轨迹交给 actor i（`recv_rollout_trajectories`），每个 actor rank 拿到 1/8 的数据。
4. **算优势**：各 rank 用自己的轨迹算 GAE（整条轨迹在一个 rank 上，不用跨卡），归一化也各自做（3.6 的 ⚠）。
5. **FSDP 训练**：global batch 512 → 每 rank 64 个决策 → 8 个 micro batch（各 8 个）梯度累加。
   - 前向 / 反向时每层先 **all-gather** 拼出完整参数，算完释放（只训 LoRA，但冻结的主干也要拼起来才能算）；
   - 反向后梯度 **reduce-scatter**，8 个 rank 的梯度求平均，每 rank 只更新自己那一份。等价于 512 的大 batch。

| 阶段 | 谁和谁 | 方式 |
|---|---|---|
| 权重同步 | actor rank 0 → 8 个 rollout | 广播（只发差值） |
| rollout | 每卡 env ↔ rollout | Ray channel 点对点；卡与卡之间不通信 |
| 交轨迹 | rollout i → actor i | Ray channel |
| 算优势 | 无 | 各 rank 独立 |
| 训练 | 8 个 actor 之间 | NCCL all-gather（参数）、reduce-scatter（梯度） |

时间大头在 rollout（pilot：rollout 约 175 s、更新约 35 s、同步约 25 s），所以评测提速里可用于 rollout 的几项
（开局等待不渲染、软重置、两批流水）对 PPO 总时长影响最大。

---

## 5. 待决定（⚠ 汇总）

| # | 问题 | 现状 | 我的建议 |
|---|---|---|---|
| 1 | 超时截断要不要 bootstrap | `auto_reset: False` 下截断被当作结束，不 bootstrap；配置注释写反了 | 保持（超时 = 失败，与评测一致），改注释，写进方案 §5.5 |
| 2 | 折扣口径 | GAE 按决策折扣 0.99；方案 §5.5 写的是按物理步 | 保持按决策 0.99（与 chunk 级奖励一致），改方案 §5.5 |
| 3 | 优势归一化范围 | 每个 rank 各自（约 8 个 episode） | 冒烟时看优势统计；不稳就在扩展里加跨卡 all-reduce |
| 4 | “每步 512 条 rollout”口径 | 按 512 个决策切 mini-batch | 回 dVLA-RL 原文核对（需装 PDF 工具） |
