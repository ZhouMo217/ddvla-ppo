# flow 线：OpenVLA 主干 + GR00T flow 匹配头 + ReinFlow PPO

路线决定见 `roadmap.md` §2（2026-11-05）与 §4.1 末尾（2026-11-11，代码放 `src/openvla_flow/`、SFT 用环境 A）。
本文记录实现细节、公式、怎么跑，以及第一次跑之前必须确认的点。

## 1. 组成

| 文件 | 作用 |
|---|---|
| `src/openvla_flow/head.py` | GR00T N1.5 flow 匹配头（从 starVLA v1.6 移植），SFT 与 RL 共用 |
| `src/openvla_flow/cross_attention_dit.py` / `action_encoder.py` | 原样搬运的 DiT / 动作编码器（NVIDIA Apache-2.0 + starVLA MIT，保留头注释） |
| `src/openvla_flow/sft.py` | 环境 A 的 SFT 胶水：头类、flow loss、分组 lr、全参数存盘 |
| `src/openvla_flow/policy.py` | RLinf 策略 `model_type: openvla_flow`（rollout / 训练重算 / value） |
| `src/openvla_flow/build.py` | RLinf 模型构建（merged 权重 + `proprio_projector--*.pt` + `action_head--*.pt`） |
| `src/openvla_flow/rlinf_ext.py` | `RLINF_EXT_MODULE` 注册（同时注册 DDVLA 线的通用 patch） |
| `src/openvla_flow/{train,eval}_embodied.py` | driver 侧注册（RLinf 在起 worker 前就校验 model_type） |
| `configs/libero_spatial_ppo_openvla_flow.yaml` / `configs/eval_libero_flow.yaml` | PPO / 评测配置 |
| `scripts/launch/launch_flow.sh` / `eval_libero.sh flow` / `sft_libero4.sh flow` | 启动入口 |
| `tests/test_flow_{head,policy,sft}.py` | CPU 单测（12+4 项） |

**不改 RLinf 源码，也不改 DDVLA 源码**：RL 侧走 `RLINF_EXT_MODULE`，SFT 侧走
`sft_finetune_entry.py` 的 exec+patch（`FLOW_HEAD=1`）。

## 2. 结构

```
观测 → OpenVLA（SigLIP+DINO → Prismatic 投影 → Llama-2-7B）
     序列 [BOS, 2×256 图像 patch + proprio token, prompt, 56 个零动作位, STOP]
     取前缀（动作位与 STOP 之前）最后一层 hidden [B, L, 4096] 作 DiT 的 cross-attention 条件
→ DiT-B（16 层，interleave self-attn，ada_norm，cross_attention_dim=4096）
   输入序列 = [state_encoder(proprio), 32 future tokens, action_encoder(x_t, t)]
→ action_decoder(1024→1024→7) = 速度 v
→ Euler：x_{t+dt} = x_t + dt·v，dt = 1/4，t 从 0（噪声）到 1（数据）
→ 逐 suite q99 反归一化 + LIBERO 夹爪变换 → [B, 8, 7] 动作
```

动作头 180M 参数。SFT 与 RL 用**同一套前缀布局**，所以 DiT 看到的条件在两边一致
（这是与 DDVLA 线同样的对拍思路）。

## 3. ReinFlow 探索与 log-prob（照抄 RLinf GR00T 的 `noise_method: reinflow`）

- 每个样本在 `idx ~ U{0..3}` 抽一个去噪步；其余 3 步是确定性 Euler。
- 在 `idx` 步：`std = ExploreNoiseNet(DiT 在动作位置的隐层)`（MLP 128→64，out_dim=7，
  每元素 log-variance 限制在 σ∈[0.08, 0.16]），`x_{t+dt} = mean + std·ε`，`ε~N(0,I)`。
- log-prob = 该步每个动作元素的 `log N(x_{t+dt}; mean, std)`，共 8×7=56 个；
  `algorithm.logprob_type: chunk_level` 把它们求和成一个决策的 log-prob（与 GR00T 一致）。
- rollout 把 `chains [B,5,8,7]` 与 `denoise_inds [B]` 放进 `forward_inputs`；
  训练时用同一份数据重算 mean/std，`tests/test_flow_policy.py` 断言两者逐位相等。
- 训练时使用 `update_epoch: 1`、`reward_type: chunk_level`、GAE，与 DDVLA 线一致。

**尺度注意**：σ∈[0.08,0.16] 时单个元素 log-prob 约 +1，一个决策求和约 +50。
PPO 的 ratio 是 `exp(Δ)`，所以对参数变化极其敏感。`logprob_scale`（默认 1.0，与 GR00T 对齐）
可以整体缩放它；第一次冒烟必须先测「一次更新后 |ratio−1|」再定 lr，不能照搬 DDVLA 的 1e-6。

## 4. 怎么跑

### 4.1 SFT（环境 A，四 suite 联合）

```bash
# head-only 冒烟（主干冻结、no_grad，几十步；确认 loss 下降 + checkpoint 能存 + RLinf 能加载）
FLOW_HEAD=1 BACKBONE_LR=0 MAX_STEPS=50 SAVE_FREQ=50 GLOBAL_BATCH=8 \
  bash scripts/launch/sft_libero4.sh flow

# 正式：全参数，主干 1e-5 / 头 1e-4，余弦到 1e-6，每 1000 步存
bash scripts/launch/sft_libero4.sh flow \
  GLOBAL_BATCH=64 MAX_STEPS=30000 SAVE_FREQ=1000 \
  HEAD_LR=1e-4 BACKBONE_LR=1e-5 LR_SCHEDULE=cosine MIN_LR=1e-6
```

输出 `<run>/<run>--<step>_chkpt/`（full model + `proprio_projector--*.pt` + `action_head--*.pt`），
RLinf 的 `openvla_flow` builder 直接读。

显存：全参数 7B 需要 gradient checkpointing（脚本对 flow 分支默认开）。
`finetune.py` 原本只支持 LoRA，flow 分支在 entry 脚本里去掉那条 assert 并换成
`save_checkpoint_full`（否则模型会被写进 `lora_adapter/` 子目录）。

### 4.2 RL（环境 B）

```bash
# 2 步冒烟（GPUs 0-3）：检查第 0 次更新 ratio 精确 1、显存、耗时、|ratio−1| 随 lr
FLOW_TRAIN_GPUS=0-3 bash scripts/launch/launch_flow.sh libero_spatial_ppo_openvla_flow \
  actor.model.model_path=<SFT ckpt> \
  actor.micro_batch_size=8 \
  runner.max_epochs=2 runner.save_interval=-1 \
  runner.logger.project_name=ddvla-ppo-debug

# 正式：Spatial、64 env × 8 epoch、48 epoch、每 4 存 + 评测
FLOW_TRAIN_GPUS=0-7 bash scripts/launch/launch_flow.sh libero_spatial_ppo_openvla_flow \
  actor.model.model_path=<SFT ckpt> runner.max_epochs=48 runner.save_interval=4
```

### 4.3 评测

```bash
bash scripts/launch/eval_libero.sh <SFT ckpt | PPO ckpt 目录> flow spatial
# 评 PPO checkpoint：PPO_CKPT=<run>/checkpoints/global_step_N/actor/model_state_dict/full_weights.pt
```

## 5. 第一次跑之前必须确认

1. **SFT 显存**：全参数 + grad ckpt 在 141 GB 上是否够；不够就 `GLOBAL_BATCH` 降到 32 或
   `BACKBONE_LR=0`（只训头）。head-only 的 loss 若降不下去，说明主干 hidden 不适配，得回到全参数。
2. **|ratio−1| 的量级**：flow 路径一次决策的 log-prob 约 +50，PPO 步长与 DDVLA 不可比。
   冒烟扫 lr（例如 1e-7 / 1e-6 / 1e-5）或先调 `logprob_scale`。
3. **rollout 速度**：每次决策 1 次 7B 前缀前向 + 4 次 DiT（条件 ~550 token）。比 DDVLA 的
   K=2 少一次 7B 前向，预计不慢；若 DiT 成为瓶颈，先减到 1 张图或截断条件 token。
4. **权重同步**：`patch_syncer` 需要能把 DiT / noise net / value head 一起同步；
   与 ddvla 相同路径，冒烟时确认第 0 次更新 ratio 精确为 1。

## 6. 与 DDVLA 线的对照

| | DDVLA 线 | flow 线 |
|---|---|---|
| 动作表示 | 56 个离散 token（256 bin） | 8×7 连续量 |
| 一次决策的前向 | K=2 次 7B（双向，全序列重算） | 1 次 7B 前缀 + 4 次 DiT |
| 探索 | 置信度 Gumbel-TopK + 温度 | ReinFlow 状态相关高斯（σ∈[0.08,0.16]） |
| log-prob | 每 token 的分类 log-prob 求和 | 每动作元素的高斯 log-prob 求和 |
| SFT | 环境 A（离散扩散 / OFT 离散） | 环境 A（flow loss，动作头另存） |
| RL | RLinf `ddvla` | RLinf `openvla_flow` |

## 7. 进度与下一步（2026-11-13 更新）

**已完成**
- 代码、配置与入口（commit `0c12891`）：`src/openvla_flow/`、SFT/RL/评测三个入口；CPU 单测
  **89 项**全过（`PYTHONPATH=src:RLinf RLinf/.venv/bin/python -m pytest -q tests/`）。其中
  `tests/test_flow_policy.py` 覆盖 PPO 最依赖的性质：rollout 采样的 log-prob 与用记录的
  `chains`/`denoise_inds` 重算的 log-prob 逐位相等（fp32）。
- **2026-11-13 SFT head-only 冒烟（GPUs 4-7）通过**：50 步、3.8 it/s（4 卡 × batch 8，主干
  `no_grad`）。滑动平均 loss：1.325 → 1.322 → 1.011 → 1.188 → 1.146 → 1.211（step 0/10/20/30/40/50）。
  checkpoint `<run>/flow-smoke-headonly--50_chkpt/`：15 GB 合并权重 + `action_head--50_checkpoint.pt`
  （345 MB，248 个张量）+ `proprio_projector--50_checkpoint.pt`（65 MB）+ `dataset_statistics.json`
  （四 suite 的 action/proprio 统计）。冒烟产物跑完即删。
- **RLinf 侧加载验证**（`scripts/smoke/flow_checkpoint_smoke.py`，env B 单卡）：builder 加载成功，
  动作头与保存文件逐张量相等（248 个）；确定性 rollout 输出 `(2,8,7)` 且夹爪 ±1；采样 rollout
  `prev_logprobs (2,56)`（和约 39）、`prev_values (2,1)`、`chains (2,5,8,7)`；重算 log-prob 与
  rollout **完全相等**（max diff 0.0000，bf16）。

**没做（下次从这里接）**
1. **SFT（head-only，VLM 冻结）**：用户 2026-11-13 决定与 openpi 的 `train_expert_only` 一致，
   SFT 也冻结 VLM，只训 flow 头（`sft_libero4.sh flow` 现在默认 `BACKBONE_LR=0`、
   `GRADIENT_CHECKPOINTING=0`，动作头以 fp32 master 构建）。冒烟实测 3.8 it/s，30k 步约 2.2 小时；
   每 1000 步存 ~15 GB，建议 `SAVE_FREQ=2000`（15 个 checkpoint ≈ 225 GB）。
   云平台用 `scripts/launch/platform_flow_sft.sh`（8 卡 × 每卡 batch 8 = 64，30k 步，约 2.2 h）：
   ```bash
   bash scripts/launch/platform_flow_sft.sh                  # 参数用环境变量覆盖
   ```
   训练结束后**自动接评测**（默认 `EVAL_AFTER=1`）：只评 Spatial 的
   `EVAL_STEPS="2000 4000 8000 16000 30000"` 五个点（每点 500 局，约 3 分钟），
   汇总在 `logs/<run>-eval-<时间>.summary`；`EVAL_AFTER=0` 可关闭，
   `EVAL_STEPS=` 留空则评全部 checkpoint，`EVAL_SUITES` 可换 suite。
   平台首次启动（2026-11-13 13:46）在第一个 `dist.barrier()` 挂了：
   `NCCL error ... Cuda failure 802 'system not yet initialized'`（环境 A 的 NCCL 2.19.3 在
   H200 容器里默认开 NVLS/CUMEM）。脚本现在默认 `NCCL_NVLS_ENABLE=0 NCCL_CUMEM_ENABLE=0`；
   若仍 802，再加 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 启动。
   本机只有 4-7 可用（0-1 是别人的 vLLM，4-7 是 keeper），本机跑用：
   ```bash
   CUDA_VISIBLE_DEVICES=4,5,6,7 GLOBAL_BATCH=32 MAX_STEPS=30000 SAVE_FREQ=2000 \
     RUN_NAME=flow-libero4-$(date +%Y%m%d-%H%M%S) bash scripts/launch/sft_libero4.sh flow
   ```
2. **SFT checkpoint 评测**（只评 Spatial；RL 起点只关心 Spatial，四 suite 留到训练后看遗忘）：
   15 个 checkpoint（每 2000 步）全评也只要 ~45 分钟（8 卡、96 env、每点 500 局约 3 分钟）。
   平台循环评测入口：
   ```bash
   bash scripts/launch/platform_eval_flow_sft.sh runs/sft/<run>            # 默认 spatial
   bash scripts/launch/platform_eval_flow_sft.sh runs/sft/<run> spatial object goal 10
   ```
   单点评测：`bash scripts/launch/eval_libero.sh <ckpt> flow spatial`。挑一个成功率 50–60% 的当
   RL 起点（和 DDVLA 线一样，起点要弱）；如果 30k 步仍 <20–30%，说明冻结 VLM 的特征不够，
   再解冻主干做 SFT（`BACKBONE_LR=1e-5 GRADIENT_CHECKPOINTING=1`）。
3. **RL 2 步冒烟**：第 0 次更新 ratio 必须精确为 1；测显存 / 各阶段耗时，并扫 lr
   （1e-7 / 1e-6 / 1e-5）看一次更新后 |ratio−1|。**第一个真风险点**：ReinFlow 一个决策的
   log-prob ≈ +50，ratio 对参数变化极敏感；必要时调 `logprob_scale`（配置里，默认 1.0）。
4. **正式 ReinFlow PPO**：Spatial、64 env × 8 epoch、48 epoch、每 4 存 + 评测。
5. 跑通后把 `docs/notes/backlog.md` 的已完成项和 `spatial_lessons` 式的经验补上。

**待办 / 小坑**
- `sft_libero4.sh` 支持 `WANDB_PROJECT`（commit `f50d9cf`）；`ddvla-ppo-debug` 项目在服务端异常
  （0.6.1 的 `init` 会 `POST /api/project` 422），2026-11-13 的冒烟用了 `flow-smoke-test-20261113`。
- SwanLab 日志整体 best-effort：4 个 rank 同时 `import swanlab` 会在 `os.mkdir(~/.swanlab)` 上撞
  `FileExistsError`（启动脚本现在先 `mkdir -p`）；任何云调用失败只打印一次、训练继续。
- 冒烟修掉的实现 bug：动作头输入 dtype（`f5147ae`）、冻结主干时把 loss 图也冻住（`8ee28d5`）、
  冒烟脚本漏合并 OFT 默认配置（`d9a971a`）。
- 全参数 SFT 每 1000 步存 ~15 GB/个（30k 步 ≈ 450 GB）；`runs/` 在共享盘，空间够但记得清理。
- 机器共享：GPUs 0-1 是别人的 vLLM；2-3、4-7 各有用户的 `gpu_keep.py`（4-7 的 keeper 在冒烟后已复原，
  用法 `cd /mnt/workspace && deepspeed --include localhost:4,5,6,7 gpu_keep.py`）。
- SFT 起点是 `models/openvla-7b`（用户 2026-11-11 决定），不是 E0 的 5k/50k。

## 8. 精度、冻结与去噪配置（2026-11-13，按 openpi 参考对齐）

RL 线严格照 RLinf 的 `libero_spatial_ppo_openpi.yaml` / `openpi/tasks/rl.py`：

| 组件 | 精度 | 实现 |
|---|---|---|
| actor / rollout 权重 | rollout 副本 BF16；actor 主权重 FP32 | `rollout.model.precision: bf16`；`actor.model.precision: fp32` + `fsdp_config.mixed_precision.*: bf16` |
| 训练前向 / 反向 | BF16（mixed precision） | FSDP mixed precision param/reduce/buffer bf16 |
| 优化器 master weights / Adam state | FP32 | actor 参数存 fp32（FSDP 分片），AdamW 状态随之 fp32；SFT 的动作头也以 fp32 构建（`init_module(..., to_bf16=False)` 的 patch），冻结的 VLA 保持 bf16 |
| log-prob / ratio / advantage / PPO loss | FP32 | `openvla_flow.policy` 里 chains、Euler 均值、噪声 std、高斯 log-prob、value 全部转 fp32 再交给 RLinf；RLinf 的 GAE/ratio/loss 在 fp32 上算 |
| 冻结 | **VLM 冻结**（vision backbone + language model + proprio projector），只训 flow 头（expert）+ ReinFlow 噪声网 + value head | `train_expert_only: True` → `OpenVLAFlowForRLActionPrediction.freeze_vlm()`（权重加载后执行） |
| 去噪步数 | **4** | `denoise_steps: 4`（头部 `num_inference_timesteps`） |
| 噪声 | `flow_noise`（= GR00T 的 `reinflow`，状态相关的 `ExploreNoiseNet`） | `noise_method: "flow_noise"`，σ∈[0.08, 0.16] |
| log-prob 聚合 | `joint_logprob: True`：每个去噪步都注入噪声，一个决策的 log-prob 取「初始噪声项 + 各步项」的**均值**（openpi 的实现），再由 RLinf 的 `chunk_level` 对 8×7 求和 | `joint_logprob: True` |
| LoRA / grad ckpt | 都关 | `is_lora: False`、`fsdp_config.gradient_checkpointing: False`（`use_orig_params: True` 是冻结/可训混排的必要条件） |

**SFT 也冻结 VLM**（2026-11-13 用户决定，与 `train_expert_only` 一致）：`sft_libero4.sh flow` 默认
`BACKBONE_LR=0`，主干前向在 `no_grad` 下跑，只有动作头（fp32 master）训练；`--use_lora False`、不存
LoRA 适配器。损失（flow matching MSE）在 fp32 里算，网络前向仍是 bf16 autocast。
