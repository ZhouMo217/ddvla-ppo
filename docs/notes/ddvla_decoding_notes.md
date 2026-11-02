# DDVLA 解码代码阅读笔记（为 P2：路径记录与 log-prob 重算做准备）

代码版本：DDVLA `libero` 分支 `d2efbc4`；对照 RLinf `c50c60b` 的 `rlinf/models/embodiment/openvla_oft/rlinf/openvla_oft_action_model.py`。行号指 DDVLA 仓库内文件。

## 1. 推理调用链

```
run_libero_eval.py → openvla_utils.get_action
  → OpenVLAForActionPrediction.predict_action          modeling_prismatic.py:1194
      拼 prompt + 56 个占位动作 token + STOP              :882 _prepare_input_for_action_prediction
      视觉特征（2 张图）+ proprio 投影成 1 个 token       :451, :462
      → _discrete_diffusion_prediction                   :1092
          所有动作位置换成 <mask>                          :1168
          → parallel_decode.decode(num_iter=12, cosine)   discrete_flow/parallel_decode.py:40
          取最后一轮 token → bin 中心 → 反归一化（q01/q99）
```

动作长度 L = 8 步 chunk × 7 维 = 56 个 token，词表最后 256 个 id 是动作 bin。`<mask>` 是 SFT 时新加的特殊 token，id 为 32001（OpenVLA 词表 32000 + `<PAD>` 之后），落在原有的 64 个填充行里，词表不扩容（finetune.py:848—854）；推理切片只取前 32000 个 id，所以不会采到 `<mask>`。

## 2. 每一轮去噪做什么（`parallel_decode.decode`）

对 step = 0…K-1：

1. 对当前序列 x（已知 token + `<mask>`）做**一次完整 7B 前向**，得到 56 个位置的 logits（:70）。
2. 每个位置从 `softmax(logits)` 独立采样一个 token（:71—77），温度固定为 1；只有仍是 mask 的位置采用新采样，已知位置保持不变（:81）。
3. 按 cosine 调度算出下一轮仍要 mask 的个数（:84—89）。
4. 置信度 = 所采 token 的概率（:102），加 Gumbel 噪声，噪声温度 `choice_temperature·(1−t/K)`（:120—124）；置信度最低的那些位置**重新变回 mask**，其余固定下来（:127）。
5. 最后一轮把所有剩余位置都填上，作为最终动作。

被重新 mask 的位置上本轮采到的 token 直接丢弃，下一轮重新采样。每轮真正固定下来的位置集合就是方案 §5.2 的 $M_k$。按 L=56 计算：

| K | 每轮新固定的 token 数 |
|---|---|
| 12（官方默认） | 1, 1, 3, 3, 4, 5, 5, 7, 6, 7, 7, 7（float32 运算；第 8 步 56·cos(π/3) 为 27.999998，取整 27） |
| 4（方案候选） | 5, 12, 18, 21 |

E2（只计最后一步）在 K=12 时只用 7 个 token，K=4 时用 21 个；两种 K 下 E1/E2 的梯度规模差异不同，§7.3 的解释边界要注意。

## 3. 训练目标（SFT）

`apply_mask_diffusion`（modeling_prismatic.py:532）：对每个样本随机抽 t∈[0,1)，按 cosine 调度 mask 掉 56 个动作位置中的一部分，只在被 mask 位置算交叉熵；STOP token 也作为标签（:756）。用的是 HF Llama 自带的 loss，也就是 logits 第 i 位预测第 i+1 位的 token。推理切片 `NUM_PATCHES+NUM_PROMPT_TOKENS : +56`（:1149）和这个错位一致；重算 log-prob 时必须用同样的切片。

## 4. 与 PPO 一致性直接相关的发现

| # | 现象 | 位置 | 对 P2 的影响 / 处理 |
|---|---|---|---|
| 1 | **采样支持集是整个文本词表**（前 32000 个 id），不只 256 个动作 bin；采到非动作 token 时用 `np.clip` 压到边界 bin | :1149—1153, :1187—1188 | 旧/新 log-prob 必须在同一支持集上算。建议像 RLinf OFT 一样把非动作 id 置 −inf（OFT 版 :350—351），但这会改变 E0 的采样分布，E0 也要用同一规则评测，并先测改动前后成功率 |
| 2 | **固定位置的选择依赖模型置信度 + Gumbel 随机数**，选择概率没有进入似然 | parallel_decode.py:102, :120 | 即方案 §5.2 所说 surrogate，dVLA-RL 论文同样丢弃选择概率（§7）。rollout 时必须**保存每个位置在第几轮被固定**（`fixed_step`），训练时不能重新抽 |
| 3 | 被重新 mask 的 token 丢弃，但它的置信度影响了选择 | :127 | 与 #2 同属 surrogate 的近似；$\tilde\ell$ 只累加 $M_k$ 上的项 |
| 4 | **注意力是完全双向的**（moojink 的 transformers 分支改了 SDPA 的 mask，只屏蔽 padding） | `.venv/.../models/llama/modeling_llama.py` 约 669—717 行 | 不能缓存图像+prompt 的 KV，每轮都是完整前向；观测 token 的 hidden state 会看到当前已填的动作 token |
| 5 | 由 #4：只有**第 1 轮（全 mask）**的观测 hidden state 不含动作信息 | — | value head 取第 1 轮前向的特征（方案 §5.4）；RLinf OFT 取的是动作前一位的 hidden state（OFT 版 :413, :563），可沿用同一位置，但必须来自全 mask 输入 |
| 6 | `mask_len` 的 clamp 用了 `.item()`，**只支持 batch=1** | parallel_decode.py:89 | 需要重写成按样本向量化的解码；重写后先在 batch=1 上与原实现逐 token 对拍（固定随机种子） |
| 7 | 推理时 K=12 写死，`topk_filter_thres` 参数实际没用 | :1180, :1144—1147 | K 由配置传入；评测脚本里的 `--topk_filter_thres` 可忽略 |
| 8 | DDVLA 前向 `position_ids=None`；RLinf OFT 用左 padding + `position_ids = mask.cumsum−1` | :1133 vs OFT 版 :318 | 两者在无 padding 时一致；RLinf 把 prompt 补到 128（左侧），要确认双向注意力下 pad 被正确屏蔽、位置编号与 SFT 时一致，否则会有分布偏移。这是环境 A/B 对拍的重点 |
| 9 | DDVLA 输入有 **proprio**（8 维，投影成 1 个 token）、2 张图、center crop | run_libero_eval.py:98—101 | RLinf OFT 的配置默认 `use_proprio: False`；适配器需加载 `proprio_projector` 权重并按相同方式拼接 |
| 10 | 反归一化按数据集统计量（`bounds_q99`），四 suite 混合训练（`libero_4_task_suites_no_noops`）时**每个 suite 各有一套统计量** | mixtures.py:209；finetune.py:629 | 联合训练后评测要按任务所属 suite 选 `unnorm_key`；RLinf 现有配置只有一个 `unnorm_key`（`libero_130` 用了合并统计量 `libero_130_no_noops_trajall`），适配器需支持按任务选择 |

## 5. 计算量

每生成一个动作 chunk，要做 K 次完整前向，序列长约 1 + 2×256 图像 patch + 1 proprio + prompt + 56 + 1 ≈ 600 token。

- 采样：K=12 时是 OFT（1 次前向）的 12 倍；K=4 时是 4 倍。
- PPO 重算：E1 每个样本也要 K 次带梯度的前向（输入是保存下来的 $x^K,\dots,x^1$），显存和时间都按 K 倍增长。K 个输入可以拼成一个大 batch 一起算，也可以逐轮算再累加 log-prob。
- E2 只需最后一轮的那一次前向，重算成本约为 E1 的 1/K。

## 6. rollout 需要保存的数据（每个环境决策）

不做 remask 时，一个位置一旦固定就不再改变，所以第 k 轮的输入 $x^k$ 可以由最终动作 $x^0$ 和此前各轮的固定位置还原：已固定位置填 $x^0$ 的 token，其余填 `<mask>`。dVLA-RL 论文算法 1 第 27 行也是这样重建的。因此不必存每轮的输入和采样结果。

| 字段 | 形状 | 说明 |
|---|---|---|
| `input_ids`, `attention_mask`, `pixel_values`, `proprio` | 同 OFT | 观测 |
| `action_tokens` | [56] int | 最终动作 token $x^0$ |
| `fixed_step` | [56] int8 | 每个位置在第几轮被固定（0…K−1），等价于各轮的 $M_k$ |
| `prev_logprobs` | [56] float32 | 旧策略下每个位置在其固定那一轮的 log-prob；训练时 E1 全部相加，E2 只加最后一轮的位置 |
| `prev_values` | [1] | 第 1 轮（全 mask）前向的 value |

## 7. 与 dVLA-RL 论文的对照（arXiv 2606.23623）

- **固定位置的选择概率不进入似然**（§4.2，式 6）：式 (4)(5) 先写出完整的 $P_{\rm unmask}(U_k)$ 项，随后丢弃，理由是 Gumbel-TopK 含不可导的排序，而且在信赖域内贡献可以忽略；梯度只算新解码位置 $M_k\subseteq U_k$ 上的 token 生成项。这与本笔记 #2、#3 的处理一致。
- **采样支持集论文没有说明**：算法 1 第 14 行只写 $x^i_{k-1}\sim p_\theta$，没有提温度、top-k 或是否限制在动作词表；骨干 MM-ACT 的动作词表与 DDVLA 不同，#1 仍要我们自己决定。§5.3 有一句“optimizes the probability of the executed greedy denoising path”，与算法 1 的采样写法不一致，以算法为准。
- **value 取第 1 轮隐状态** $h^{(0)}$（算法 1 第 17 行），与 #5 一致。
- **chunk 级**：reward type 和 log-probability type 都是 chunk-level，一个环境决策对应一个优势和一个路径 log-prob（附录 C 表 4）。
- **LIBERO 设置**（附录 C）：四 suite 联合 SFT（每 suite 500 条演示），**K=2**，chunk 16，256×256，PPO epoch 1，每步 512 条 rollout，critic warmup 50 步，actor lr 3e-5，value lr 2e-3，clip 0.2，value clip 0.2，γ=0.99，λ=0.95，最大步数 Spatial 256 / Object 320 / Goal 320 / Long 512。
- **报告口径**：主表是训练中观察到的最佳在线 rollout 成功率（§5.1），不是固定 checkpoint 的独立测试；SFT 起点 MM-ACT* 平均 88.1%。本项目主表按 §8.3 用固定 checkpoint，不与其数字直接比较。

## 8. 建议的 P2 实现顺序

1. 在环境 A 里把 `decode` 改写成 batch 版，并输出上表的字段；固定种子与原实现逐 token 对拍（#6）。
2. 写 `recompute_logprobs(obs, step_inputs, step_tokens, fixed_mask)`：参数不变时与 rollout 的 `prev_logprobs` 一致（方案 §11.1 零更新检查），先 FP32、batch=1。
3. 决定支持集规则（#1），用它重测 E0 在 Spatial 上的成功率，确认没有掉点。
4. 移植到 RLinf：以 `openvla_oft/rlinf/openvla_oft_action_model.py` 为模板，通过 `RLINF_EXT_MODULE` 注册新模型；补 proprio（#9）、按任务选 `unnorm_key`（#10）；同一观测在环境 A 和 B 输出对拍（#8）。
5. 路径聚合放在模型 `default_forward` 里，返回每个决策一个 log-prob，避免 RLinf 默认的 token-level ratio（方案 §5.3）。
