# RLinf 适配器设计（P2，草案）

代码版本：RLinf `c50c60b`。目标是让 DDVLA 在 RLinf 里完成 rollout → 记录路径 → 训练重算 → PPO 更新，**不改 RLinf 源码**，全部通过 `RLINF_EXT_MODULE` 注册。

## 1. RLinf 的调用约定（已读代码确认）

| 环节 | RLinf 怎么调 | 依据 |
|---|---|---|
| rollout | `predict_action_batch(env_obs=..., do_sample, temperature, top_k, top_p, max_new_tokens)`，返回 `(actions, {"prev_logprobs", "prev_values", "forward_inputs"})`；新 model_type 不会收到 `mode` | `workers/rollout/hf/huggingface_worker.py:504-567` |
| 训练 | `model(forward_inputs=..., compute_logprobs=True, compute_entropy=..., compute_values=..., use_cache=False, **kwargs)`；**只有 openvla / openvla_oft / pi0_fast 会被传入 `temperature`、`top_k`** | `workers/actor/embodied_fsdp_actor_worker.py:725-745` |
| 路径聚合 | `logprob_type: chunk_level` 先把每个决策的全部 token log-prob 求和，再算 ratio；一个决策对应一个 ratio 和一个优势 | `algorithms/utils.py:365-368` |
| 动作后处理 | LIBERO 的夹爪变换（`2x-1` 再取反号）只对内置 OpenVLA 类型生效，新类型原样传给环境 | `envs/action_utils.py:75-89` |
| FSDP 切分 | ViT / PrismaticProjector 的 wrap 规则只对内置 OpenVLA 类型自动添加；新类型需在 yaml 的 `fsdp_config.wrap_policy` 里写 | `hybrid_engines/fsdp/utils.py:313-335` |
| 一致性诊断 | `recompute_logprobs` 开关只接受 openvla / openvla_oft / lingbotvlav2 | `config.py:1111-1124` |

## 2. 设计

- **E1/E2 不改 loss**：用 `logprob_type: chunk_level` + `reward_type: chunk_level`。模型返回 `[B, 56]` 的逐位置 log-prob：
  - E1：56 个位置都填（`recompute_logprobs` 全部轮次）；
  - E2：只有最后一轮固定的位置有值，其余为 0（`steps=[K-1]`，只需 1 次前向）。
  rollout 端的 `prev_logprobs` 用同一规则置 0，所以 RLinf 求和后正好是对应目标。规则由模型配置 `path_objective: full | last_step` 决定，rollout 和训练读同一个字段。
- **`forward_inputs`**：观测（`input_ids`、`attention_mask`、`pixel_values`、`proprio`）+ `action_tokens [B,56]` + `fixed_step [B,56]` + 采样时用的 `temperature [B]`。训练端从这里读温度，而不依赖 RLinf 传参（新类型收不到 `temperature`）。
- **模型类**：继承 RLinf 的 `OpenVLAOFTForRLActionPrediction`，复用图像/文本预处理、左 padding、位置编号和 logits 切片约定，改三处：
  1. 动作位置的输入嵌入改用 `<mask>` 或已固定 token 的嵌入（OFT 是置零）；
  2. rollout 调 `decoding.decode`，训练调 `decoding.recompute_logprobs`，`logits_fn` 支持 batch；
  3. value head 取第 1 轮（全 mask）前向中动作前一位的隐状态，与 OFT 取的位置相同、但来自全 mask 输入。
- **proprio**：DDVLA 训练时用了 proprio（1 个投影 token），不加的话 E0 起点就不对，A/B 对拍也过不了。所以这一项要在适配器第一版里做，不能往后放。
- **夹爪变换**：在 `predict_action_batch` 内部做，和 OFT 在 LIBERO 上的变换一致。
- **FSDP**：在我们的 yaml 里写 wrap 规则（LlamaDecoderLayer / VisionTransformer / PrismaticProjector / value head）。

## 3. 已定（2026-11-02）

1. model_type 用新名字 **`ddvla`**，通过 `RLINF_EXT_MODULE` 注册；RLinf 中只对内置 OpenVLA 类型生效的分支（温度传参、夹爪变换、FSDP wrap 规则）按上面的设计自行处理；不用 RLinf 自带的 `recompute_logprobs` 诊断，用本项目的零更新单测与 GPU 检查代替。
2. **proprio 在第一版就做**（DDVLA 训练时用了 proprio；不加则 E0 起点不对，A/B 对拍也过不了）。按 suite 反归一化仍往后放。
