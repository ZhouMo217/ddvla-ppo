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
