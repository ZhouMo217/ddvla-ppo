# 路线与决策记录

方案文档（`docs/OpenVLA离散扩散-PPO项目规划与实验方案.md`）写的是最初计划；之后实际做了什么、为什么改，都记在这里。
每条决策写日期和“谁定的”（用户 / 助手自定），助手自定的条目用户可以随时推翻。新决策加在对应小节末尾，不要改旧条目，作废的条目标“已作废”。

## 1. 已完成的结果（截至 2026-11-05）

| 实验 | 结果 | 记录 |
|---|---|---|
| E-1 SFT（OFT 离散并行解码，四 suite 联合，5 万步） | 四 suite 平均 95.2% | `eval_matrix_e0.md` |
| E0 SFT（DDVLA，四 suite 联合，5 万步，K=2，仅动作 bin） | 95.5–95.7%；K=1/2/4/8/12 与 greedy 都在噪声内 | `eval_matrix_e0.md` |
| E1 run1（四 suite 联合 PPO，LoRA r32，lr 3e-5，200 步） | step 80–200 平均 95.4–95.8%，没有提升；approx_kl ≈0.1 偏高 | `ppo_training_explained.md` |
| E1 LIBERO-10（LoRA，lr 1e-5，512 条轨迹/步） | 只跑 1 步就停了：critic warm-up 50 个优化步占了大半预算 | 下文 2026-11-05 |
| E0 5k 弱起点，fp16 PPO（Spatial，96 epoch，`20261111-054323`） | **step 80 = 99.8%**（单次 500 局），64/76 = 99.4%，48 = 99.0%，96 = 98.2%；曲线 4→40 epoch 87.4→99.2，之后在 99% 平台 | 本文 §3.6 |
| E0 50k 好起点，fp16 PPO（Spatial，resume 至 step 32，`20261110-124056`） | step 32 = 99.0%（单次），step 28 = 97.8% | 本文 §3.6 |

结论：起点已经 95%+，RL 几乎没有提升空间。所以改成从弱起点出发、在单个短 suite 上做 RL。
（2026-11-12 更新：弱起点这条线已经做到 99.8%，见 §3.6。）

## 2. 决策记录

- 2026-11-02（助手自定）：RL 用 LoRA（r32）。用户当时问过全量，但没有定下来。**已被 2026-11-05 的决定取代。**
- 2026-11-04（用户）：PPO 用 K=2，只在动作 bin 上采样。
- 2026-11-05（用户）：LIBERO-10 那条 run 不重启了，以后可能再看。
- 2026-11-05（用户）：以后只在**最短的 suite LIBERO-Spatial** 上做 RL（成功轨迹平均 104 步）。
- 2026-11-05（用户）：DDVLA 在 Spatial 上的 RL 用**全参数**更新，actor lr 用 RLinf 官方 π0 spatial PPO 的 **5e-6**。
  - 原因：和官方配置对齐，也和 flow 那条线（全量）一致，两条线才能对比。
  - 代价：每步权重同步 18–60 s（3 步诊断 `logs/diag_full.log`）；边训边评可能显存不够，到时先测峰值，不够就改成训练完再评。
- 2026-11-05（用户）：RL 起点要弱，目标成功率约 50–60%。先在 Spatial 上扫 E0 的 5k–50k checkpoint（`scripts/launch/sweep_e0_spatial.sh`，脚本已于 2026-11-12 清理）来选。
  - 第 0 步（原始 openvla-7b）走不了 ddvla 路径：没有 proprio 投影器，`<mask>` 也没训过。所以最早能评的是 5k。
  - 如果 5k 也很高，就要更早存 checkpoint，或者用少量数据做 SFT。
- 2026-11-05（用户）：下一个实验是 **OpenVLA 风格的 VLM 主干 + GR00T 风格的 flow matching 动作头，通过 starVLA 实现**，然后做 ReinFlow PPO。动作头**不自己写**，用 starVLA 现成的；RLinf 里已经有 `rlinf/models/embodiment/starvla`。
  - SFT：全量，最多 3 万步，余弦学习率，参照 RLinf `examples/sft/config/libero_sft_openpi.yaml`（lr 2.5e-5，warmup 1000，batch 128，wd 1e-10）。
  - RL：参照 `libero_spatial_ppo_openpi.yaml`（64 env × rollout_epoch 8，update_epoch 4，global 2048，lr 5e-6，全量，value_lr 1e-4，4 步去噪，flow_noise std ∈ [0.08, 0.16]）。
  - 如果 flow 这条线有效，就用同样的流程重做 DDVLA。

- 2026-11-05 16:57（用户）：E0 5k 的 Spatial 83.6% **够跑 RL**，就用它当 DDVLA Spatial RL 的起点；扫描的其余 checkpoint 不再评（扫描已停）。
- 2026-11-05 17:05（用户）：flow 线 SFT 用**四个 suite 联合**训练（不是只用 Spatial）；主干是 OpenVLA，接 GR00T 动作头；**主干和动作头学习率分开**（初值参照 starVLA：主干 1e-5，动作头 1e-4，冒烟看 loss 再定）。
- 2026-11-05（助手修正）：critic warm-up 在 RLinf 里按**优化步**计数（`fsdp_model_manager.optimizer_steps`），不是训练步；预热期间 actor 冻结，approx_kl 必然为 0，所以在预热期间做的 "KL=0" 冒烟检查无效（E1 冒烟就犯了这个错）。Spatial 配置：正式 run 预热 16 个优化步 = 4 个训练步；冒烟用 `actor.optim.critic_warmup_steps=0`，让第 2 步开头的 KL 检查发生在一次真实更新 + 权重同步之后。

## 3. 当前在做的事

### 3.1 E0 Spatial 扫描（2026-11-05 16:35 启动）

`bash scripts/launch/sweep_e0_spatial.sh`（已清理）：两条队列，每条 4 张 GPU（0-3 / 4-7），每个 checkpoint 评 500 个 episode。
- 第一次跑时，10k 和 20k 加载失败：多个进程同时写 HF 的动态模块缓存。已经加了“先逐个 checkpoint 串行预热缓存”，重跑时会跳过已经出结果的 checkpoint。
- 已出结果：5k = 83.6%，已经高于 50–60% 的目标。如果更早的 checkpoint 都没有，就要从头 SFT，每 500–1000 步存一次。
- 结果：`runs/eval/E0-sweep-spatial-<k>k/summary.txt`
- 汇总：`logs/sweep_e0_spatial_summary.txt`

### 3.2 DDVLA Spatial 全量 PPO（配置已写，未启动）

配置：`configs/libero_spatial_ppo_ddvla.yaml`，由 LIBERO-10 配置派生。
- 任务：libero_130 的 0–9 号任务，步数上限 256
- 更新方式：`is_lora: False`，lr 5e-6，value_lr 2e-3
- 每步：512 条轨迹，global batch 4096（每个训练步 4 次优化），critic warm-up 16 个优化步（= 4 个训练步）

启动前要做的事：
1. ~~用扫描结果选起点~~：E0 5k（83.6%），已写进配置（commit ed01ab5）。
2. ~~让评测脚本能评全量 checkpoint~~：`PPO_LORA_RANK=0`，`eval_watch.sh` 加了 `SUITES`（commit ed01ab5）。原问题：现在 `PPO_FLAGS` 写死了 LoRA 的结构，而且默认评四个 suite。**扫描跑完前不能改 `eval_libero.sh`**，因为 bash 是边执行边读脚本的。
3. 先跑 2 步冒烟：确认第 0 次更新 approx_kl == 0，测显存峰值和每个阶段的耗时，再定 `max_epochs`。
4. 全量 checkpoint 的保存格式（`full_weights.pt`）还没在 GPU 上验证过：3 步诊断没有存盘。

### 3.3 starVLA + GR00T flow 头

路线已定：见 §4.1（2026-11-11 的条目改了代码位置与 SFT 归属）。

**2026-11-11：flow 线开始实现**（用户“先更新路线图”之后）。计划见本次会话的计划文件，落地后补 `docs/notes/flow_line.md`：
- 新包 `src/openvla_flow/`：`head.py`（starVLA v1.6 的 GR00T DiT 头移植 + `ExploreNoiseNet`）、`policy.py`（`model_type: openvla_flow`）、`build.py`、`rlinf_ext.py`；
- SFT：`scripts/launch/sft_libero4.sh` 新分支 `flow`（环境 A，起点 `models/openvla-7b`，四 suite 联合，主干 1e-5 / 头 1e-4，余弦，每 500 步存）；
- RL：`configs/libero_spatial_ppo_openvla_flow.yaml` + `scripts/launch/launch_flow.sh` + `eval_libero.sh` 的 `openvla_flow` 分支；
- 顺序：CPU 单测（rollout logprob 与重算逐位相等）→ head-only SFT 冒烟 → 全参数 SFT → RL 2 步冒烟 → Spatial ReinFlow PPO。

### 3.4 DDVLA Spatial 全量 PPO run1（2026-11-05 19:25 启动）

`runs/libero_spatial_ppo_ddvla-20261105-192458`（experiment `spatial_ddvla_e0-5k_full_run1`），配置 commit e11bb46：
- 起点 E0 5k，全参数，fp32 主权重（计算和 rollout 仍是 bf16），value 输入 detach；
- critic 预热 0；lr 预热 2 个**训练步**（第 1 步 lr 为 0，第 2 步 2.5e-6，第 3 步起 5e-6）；
- 48 步，每 4 步存盘，并自动评测 Spatial（`eval_watch.sh`）；
- 逐 mini-batch 的 KL 记录在 `runs/diag/kltrace-spatial-run1-1105-1924`。

三次冒烟的结论、评测噪声和贪心评测结果见 `smoke_diag_records.md`。

**run1 已停（20:12，助手按事先说明的规则停的）**：lr 5e-6 太大。
- epoch 1：lr 为 0（RLinf 预热系数 step/W），在线成功率 83.2%；
- epoch 2：lr 2.5e-6，\|ratio−1\| 在本 epoch 内 0.14 → 0.43；
- epoch 3：lr 5e-6，同步检查通过（mb0 精确为 1），但一次更新后 0.44，两次后 1.0（clip 60%，单样本 ratio 最大 7.9）。
- 没有存 checkpoint。KL 记录 `runs/diag/kltrace-spatial-run1-1105-1924`。

**run2（20:13 启动）**：`runs/libero_spatial_ppo_ddvla-20261105-201319`（experiment `spatial_ddvla_e0-5k_full_lr1e-6_run2`）。
- 配置 commit 43f3046：lr 1e-6，不做 lr 预热，其余同 run1；
- KL 记录 `runs/diag/kltrace-spatial-run2-1105-2013`；
- 48 个 epoch，每 4 个存盘并评测 Spatial。
- 2026-11-05（助手自定）：actor lr 从用户定的 5e-6 降到 1e-6，依据是上面的 KL 数据。

### 3.5 DDVLA Spatial 全量 PPO 结果（2026-11-06）

run2（4 个 epoch，lr 1e-6）接 run3（44 个 epoch，KL 自适应 lr）：`runs/libero_spatial_ppo_ddvla-20261105-212143`。
- 最终 checkpoint epoch 48：Spatial **97.3%**（3×500 局）。起点 E0 5k 为 84.1%，提升 13.2 个点，与 E0 50k SFT（96.6–97.0）持平。
- 曲线逐 checkpoint 的数字、配置演变与经验，见 `spatial_ppo_lessons.md`。

### 3.6 Spatial PPO 最终结果与清理（2026-11-12）

两条 fp16 Spatial PPO 结果（都是单次 500 局评测，评测噪声约 ±0.65）：

| run | 起点 | 预算 | 结果 |
|---|---|---|---|
| `runs/libero_spatial_ppo_ddvla-20261111-054323` | E0 5k（弱，84%） | 96 epoch，fp16，uniform task | 4→40 epoch 87.4→99.2；48=99.0，64=99.4，76=99.4，**80=99.8**，96=98.2 |
| `runs/libero_spatial_ppo_ddvla-20261110-124056` | E0 50k（好，~97%） | resume 至 step 32 | 28=97.8，**32=99.0** |

2026-11-12（用户）清理：只保留上面两个 run（96ep 那个精简到 step 40/48/64/80/96 五个 checkpoint）、
两个 SFT run（`runs/sft/`）、`runs/eval`（618 MB，文档里数字的证据）与 `runs/{diag,ab_parity}`；
其余 23 个 run 目录（旧 bf16 的 run2/run3、resume4c/resume6、50k fp16 原 run、E1 联合 run、各种 stub）
连同 15 个训练日志删除，释放约 5.1 TB（`runs/` 6.2 TB → 1.1 TB）。第二轮（同一用户指示）又删了 `runs/diag`（旧 run 的 KL trace）、
`runs/ab_parity`（2026-11-02 的 A/B 对拍产物）和 73 个失效的 eval 目录 —— `runs/eval` 只剩 SFT 的证据和上面两个 run 的评测。
2026-11-12 还清理了 `scripts/`：GPU keeper 相关（`maint/{keeper_after_run,restore_keeper_1to7,eval_5k_fp16_with_keeper}.sh`）
和一次性实验入口（`launch/{chain_eval50k_then_run3,fp16_smoke_then_run,platform_50k_fp16_resume24,
platform_50k_fp16_uniform_from32,platform_5k_fp16_run,sweep_e0_spatial,eval_matrix_e0}.sh`）删除；
保留 `launch.sh`、`launch_flow.sh`、`eval_libero.sh`、`sft_libero4.sh`（+ entry）、`eval_watch.sh`、`train_with_eval*.sh`。
远端 SwanLab 同步删了 11 个 run
（ddvla-ppo 9 个 + ddvla-ppo-debug 2 个，`scripts/maint/swanlab_cleanup.py` 里是这次的清单），
保留 `spatial_ddvla_e0-5k_fp16_96ep`、`spatial_ddvla_e0-50k_fp16_taskw4x5_resume24` 和两个 SFT run。

## 4. starVLA / GR00T 调研（2026-11-05）

**结论：starVLA 没有 OpenVLA（Prismatic + Llama-2）主干，RLinf 的 starVLA 封装也只认 Qwen 系。**
- starVLA 支持的 VLM（v1.6，`model/modules/vlm/`）：Qwen2.5/3/3.5-VL、Florence2、CosmosReason2、Gemma4、MiniCPM-V、Molmo2、PaliGemma（OpenPI）、VILA。
- RLinf 封装：
  - VLM 必须提供 `qwen_vl_interface`（`rlinf/models/embodiment/starvla/utils/profile.py:100-107`）。
  - VLM 类型只能是 qwen / florence / cosmos（`profile.py:25-29`）。
  - 动作头支持 fast / oft / adapter / pi / gr00t / dual，按 `framework_name` 的子串选（如 `QwenGR00T`）。
- RLinf 里 starVLA flow 头的 RL 探索：
  - 每次 rollout 随机选一个去噪步，只在这一步加高斯噪声，std = exp(`actor_logstd`)·√dt（`action_heads/flowmatching.py:629-687`）。
  - `actor_logstd` 是一个与状态无关的可学习参数（初值 −2.5）。
  - 这**不是 ReinFlow**：ReinFlow 用 noise net，噪声随状态变化。
  - 要做 ReinFlow，得把 RLinf GR00T 自带的 `ExploreNoiseNet` 移植进来（`rlinf/models/embodiment/gr00t/gr00t_n1d5/gr00t_action_model.py:75-83,186-214`），在 `flowmatching.py:477,679` 两处把 `actor_logstd` 换成 noise net 的输出，约 100 行。
- RLinf 没有 starVLA 的 SFT，也没有 starVLA 的 PPO 示例。
  - 唯一的示例是 `libero_spatial_grpo_starvla.yaml`（QwenOFT + GRPO）。
  - SFT 要用 starVLA 自己的 trainer，数据格式是 LeRobot（`IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot`）；本地只有 RLDS。
- starVLA 没装。RLinf `requirements/install.sh --model starvla` 会 clone v1.6，需要另建 venv（transformers 版本和环境 B 冲突的可能性大）。
- 现成 checkpoint：HF `StarVLA/bench-libero` 里有 Qwen2.5-VL-GR00T（四 suite 联合，3 万步），Spatial 97.8%，起点太强，所以还是要自己 SFT 或者取早期 checkpoint。

可选路线：
- **A. Qwen2.5-VL-3B + GR00T 头**：主干换掉，其他都用现成的。工作量：小到中。
- **B. 在 starVLA 里自写 Prismatic VLM 模块 + framework，同时改 RLinf 封装**：保留 OpenVLA 主干。工作量：大，而且没有官方 baseline。
- **C. RLinf 原生 GR00T N1.5**：ReinFlow 现成（`noise_method: reinflow`），但主干是 Eagle，也不是 OpenVLA。工作量：最小。

~~等用户选（见 §5）。~~ **已定（2026-11-05，用户）：都不选。代码都在 RLinf 仓库里实现**，不用 starVLA 的 trainer，也不装 starVLA 包。见 §4.1。（**已作废 2026-11-11**：代码位置与 SFT 归属改由 §4.1 末尾的条目决定。）

### 4.1 flow 线实现方案（RLinf 内，2026-11-05；代码位置与 SFT 已由本节末尾 2026-11-11 的条目取代）

- **主干**：保留 OpenVLA（Prismatic + Llama-2 7B），复用 RLinf `openvla_oft` 和我们 `ddvla` 策略的输入构造（2 张图、proprio、按 suite 反归一化）。
- **动作头**：从 starVLA v1.6 抄 GR00T 动作头（MIT 许可，源码只读放在 `third_party/starVLA`）。
  - 涉及的文件：`GR00T_ActionHeader.py`（约 450 行）、`flow_matching_head/cross_attention_dit.py`、`action_encoder.py`。
  - 只依赖 torch、transformers、diffusers，环境 B 都有（diffusers 0.30.3）。
  - 接法和 starVLA 的 `QwenGR00T` 一样：VLM 最后一层 hidden states（OpenVLA 是 4096 维）作为 DiT 的 cross-attention 输入；DiT-B；action_horizon 8，action_dim 7，state_dim 8。
- **RL**：ReinFlow 噪声网络直接用 RLinf 的 `ExploreNoiseNet`（`rlinf/models/embodiment/modules/explore_noise_net.py`）。
  - 噪声注入和 log-prob 参照 RLinf GR00T 的 `noise_method: reinflow`（`gr00t_n1d5/gr00t_action_model.py:85-99,186-326,348-385`）。
  - value head 用 RLinf 的 `ValueHead`。
- ~~**在 RLinf 里新增**：一个模型类型（暂名 `openvla_flow`，代码放 RLinf 的 `rlinf/models/embodiment/` 下）、一份 PPO 配置。~~（**已作废 2026-11-11**：代码放本仓库 `src/openvla_flow/`，见本节末尾。）
- ~~**SFT**：也在 RLinf 里做，接到 `rlinf/workers/sft/fsdp_vla_sft_worker.py`。~~（**已作废 2026-11-11**：SFT 用环境 A 的 `finetune.py`，见本节末尾。）
  - 数据用本地 RLDS，复用 prismatic 的 RLDS 管线（环境 B 有 tensorflow 2.15）。
  - 超参参照 `libero_sft_openpi.yaml`。

**2026-11-11（用户）：flow 线代码位置与 SFT 归属**
- 代码放 `src/openvla_flow/`，与 `src/ddvla_ppo/` **平级的新包**（同一个 ddvla-ppo 仓库，共用 `configs/`、`scripts/`、`tests/`、venv）。RL 侧仍用 `RLINF_EXT_MODULE=openvla_flow.rlinf_ext` 注册 `model_type: openvla_flow`，**不改 RLinf 源码**；这条线暂不作为 RLinf 的 PR 上游。
- SFT 走**环境 A** 的 `vla-scripts/finetune.py`，经 `scripts/launch/sft_finetune_entry.py` 的 exec+patch 接入（`FLOW_HEAD=1`）：不改 DDVLA 源码，`--use_l1_regression True` 借用现成的动作头构建/优化器/存盘路径。
  - 原因：RLinf 没有 OpenVLA 的 SFT 数据管线（`fsdp_vla_sft_worker.build_dataloader` 对未知 `model_type` 直接 KeyError，要新写 RLDS dataloader/collator/sharding）；环境 A 的 4-suite RLDS、proprio、q99 归一化、checkpoint 格式（merged model + `proprio_projector--*.pt` + `action_head--*.pt`）都是现成的，且与 DDVLA 线共用同一套 SFT 工具。
- SFT 起点（用户）：`models/openvla-7b` 原始权重，不用 E0 的 5k/50k 合并权重。
- 实验顺序（助手按计划整理，见 `docs/notes/flow_line.md`）：GR00T DiT 头 + RLinf 策略 + 配置/启动脚本 → head-only SFT 冒烟 → 全参数 4-suite SFT（主干 1e-5 / 头 1e-4，余弦，每 500 步存）→ Spatial ReinFlow PPO。

## 5. 还没和用户确认的细节

- ~~flow 线 SFT 数据~~：已定，四 suite 联合（用户 2026-11-05）。
- ~~flow 线 SFT 学习率是否分开~~：已定，分开（用户 2026-11-05）。具体数值待冒烟。

- DDVLA spatial 的 value_lr：沿用 2e-3（dVLA-RL）还是官方 π0 的 1e-4？现在用的是 2e-3（助手自定）。
- update_epoch：DDVLA 线用 1（dVLA-RL），官方 π0 用 4。现在用 1（助手自定）。
- critic_warmup_steps 16（助手自定；官方 π0 是 0）。
- 训练中评测时只评 Spatial（快），训练结束后再评四个 suite 看遗忘？（助手打算这样做）
