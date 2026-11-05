# 经验报告：DDVLA Spatial 全量 PPO 的冒烟与上线（2026-11-05）

本次目标：从 E0 5k（Spatial 约 84%）出发，在 LIBERO-Spatial 上做全参数 PPO。用了三次冒烟才得到一份正确的配置，2026-11-05 19:25 启动正式 run1。
冒烟的逐项数字见 `smoke_diag_records.md`，batch 与各种次数的关系见 `ppo_training_explained.md` §3.9。

## 1. 结论速览

| # | 问题 | 怎么发现的 | 修复 | commit |
|---|---|---|---|---|
| 1 | **bf16 主权重吞掉大部分更新**：5e-6 的更新加到 \|w\| 大于约 1e-3 的 bf16 权重上会被舍入掉 | RLinf 启动警告；checkpoint 逐模块对比，8 次更新后只有 5–11% 的元素变了 | actor 用 fp32 主权重，计算和 rollout 仍是 bf16 | 0adeeea |
| 2 | **一次更新就推出信任域**：Adam 第一步 m̂/√v̂ = sign(g)，每个参数都恰好走 lr；路径 log-prob 是 56 个 token 之和，对参数很敏感 | 逐 mini-batch 的 KL 记录：5e-6 下一次更新后 \|ratio−1\| 为 0.46–0.52；1.25e-6 下为 0.107（与 lr 成正比）；Adam 有 4 次历史后同样 lr 只有 0.15 | lr 预热 | e11bb46、549b2ef |
| 3 | **value 梯度进入主干**：未 detach 时，主干的更新是策略梯度与 value 梯度之和，且 PPO 的 clip 管不住 value loss 对策略的改动 | 对照官方 π0（`detach_critic_input: True`）；A/B 冒烟显示只占 KL 的约 12% | `detach_critic_input: True` | 89becae |
| 4 | **两种预热的计数单位不同**：critic 预热按**优化步**计；lr 预热按**训练步**计，而且 RLinf 的系数是 step/W，第 1 个训练步 lr 为 0 | 读源码（`fsdp_model_manager.py:466,481`、`embodied_fsdp_actor_worker.py:695`）；smoke3 第 1 步的 ratio 全部精确为 1 | critic 预热改为 0（与官方一致）；lr 预热 2 个训练步；系数改为 (step+1)/(W+1)（run1 之后的运行生效） | e11bb46、549b2ef |
| 5 | **critic 预热期间做 KL=0 检查无效**：预热时 actor 冻结，KL 必然为 0（E1 冒烟就这么误判过） | 对照 LIBERO-10 那次的 KL 记录 | 冒烟时关掉 critic 预热；零更新检查必须在一次真实更新并同步之后做 | — |
| 6 | **训练连上了评测的 Ray 集群**：RLinf 默认 `ray.init(address="auto")`，评测结束清理自己的 Ray 时，训练跟着挂了 | smoke3 第一次运行在 18:46 挂掉，日志里有 "Connecting to existing Ray cluster" | 训练也用私有 Ray（`DDVLA_RAY_TMPDIR`） | 2f4b567 |
| 7 | **评测脚本只认 LoRA 格式的 checkpoint** | 读脚本 | `PPO_LORA_RANK=0`；`eval_watch.sh` 增加 `SUITES` | ed01ab5 |
| 8 | **我自己的等待命令匹配到了自己**：用 `pgrep -f <实验名>` 判断训练是否还在，结果匹配到了等待命令本身，GPU 空转了 25 分钟；之后 `pkill -f` 又杀掉了自己的 shell | GPU 显存为 0，但脚本一直报"还在跑" | 改用 PID 判断 | — |
| 9 | **官方 lr 5e-6 对这个策略太大**：一次更新造成的 \|ratio−1\| 大约每 1e-6 增加 0.09 | run1 第 3 个 epoch 内从 0.44 涨到 1.0 | lr 降到 1e-6，不做 lr 预热 | 43f3046 |

## 2. 关键数字

- **每个 epoch**（512 条轨迹、4 次更新）：rollout 约 480 s，训练约 410 s，同步 26 s（bf16）或 42–49 s（fp32），合计约 16 分钟。
- **显存**：bf16 主权重 50–54 GB/卡，fp32 主权重峰值 71.8 GB/卡（run1 实测）。评测约 27 GB/卡，可以和训练同时跑（141 GB 卡）。
- **一致性**：rollout 和 actor 的 log-prob 在参数不变时逐位相等（每个 epoch 的 mb0 ratio 精确为 1）。前提是 `micro_batch_size` 等于 rollout 每次推理的 batch（8）。
- **起点**：E0 5k 在 Spatial 上三次标准评测 83.6 / 84.4 / 84.2；run1 第 1 个 epoch 的在线成功率 83.2%（512 局），两者一致。

## 3. 评测方面的经验

- **噪声**：500 局、成功率 85% 时，理论标准差约 1.6 个点；单个任务波动更大。实测同一 checkpoint 三次评测相差最多 2 个点。差几个点的结论要靠多次评测（每个开局多评几遍）。
- **噪声来源**：不是种子没控制，而是 5k 策略本身随机性强。很多开局的成功率处在中间，每次评测都在重新抽样。flow matching 模型通常更确定、成功率更高，所以显得稳定。
- **温度**：E0 5k 贪心解码只有 59.2%，温度 1.0 采样是 84.1%（50k 时两者相同）。评测必须用温度 1.0；RL 过程中要盯熵。
- **训练集即评测集**：RL 抽开局用的 500 个初始状态，就是标准评测的那 500 个。成功率衡量的是在这些开局上练得多好，不是泛化能力（RLinf π0 与 dVLA-RL 也是如此）。

## 4. 与参考对照（run2 配置）

| | run2 | RLinf 官方 π0 Spatial | dVLA-RL |
|---|---|---|---|
| 训练方式 | 全参数，fp32 主权重 | 全参数，fp32 | 论文未写 |
| actor / value lr | **1e-6** / 2e-3 | 5e-6 / 1e-4 | 3e-5 / 2e-3 |
| value 输入 detach | 是 | 是 | 未写 |
| critic 预热 | 0 | 0 | 50（单位未写） |
| lr 预热 | 无 | 无 | 未写 |
| 每 epoch 轨迹数 | 512 | 512 | 512 |
| 每 epoch 更新次数 | 4 | 48 | 不明确 |
| epoch 数 | 48（之后按曲线决定停或续） | 1000（不设上限） | Spatial 约 160 |

## 5. 下一次启动 RL 前的检查清单（flow 线也适用）

1. 主权重的精度：全参数时必须是 fp32（看 RLinf 启动警告）。
2. 预热的单位：critic 预热按优化步、lr 预热按训练步算，确认第 1 步的 lr 不是 0。
3. 冒烟时关掉 critic 预热；零更新检查（mb0 的 ratio 精确为 1）必须在一次真实更新并同步之后看。
4. 打开逐 mini-batch 的 KL 记录（`DDVLA_KL_TRACE_DIR`），看第一次更新后的 \|ratio−1\|，目标在 0.1 左右、一个 epoch 结束时不超过 0.2；lr 不要直接照搬别的模型的配置，先用这个指标量一下。
5. 训练和评测都用私有 Ray；判断进程是否还在用 PID，不要用 `pgrep -f`。
6. 评测加载 checkpoint 的格式（LoRA 还是全量）要和训练一致；先在冒烟 checkpoint 上试评一次。
7. 显存：记录训练的峰值（`scripts/diag/gpu_mem_peak.sh`），确认能和评测同时跑。

## 6. 正式运行

### run1（`libero_spatial_ppo_ddvla-20261105-192458`，lr 5e-6，lr 预热 2 个 epoch；20:12 停止）

| epoch | lr | mb1 | mb2 | mb3 | 说明 |
|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 | 预热系数 step/W，白跑；在线成功率 83.2% |
| 2 | 2.5e-6 | 0.140 | 0.345 | 0.431（clip 47%） | 第一次真实更新 |
| 3 | 5e-6 | 0.437（51%） | **1.005（60%）** | — | mb0 精确为 1（fp32 主权重下的同步检查通过）；已发散，手动停止 |

**结论**：RLinf 官方 π0 用的 5e-6 对这个策略太大。一次更新造成的 \|ratio−1\| 大约每 1e-6 增加 0.09（1.25e-6 时 0.107，2.5e-6 时 0.14，5e-6 时 0.44–0.52），Adam 有了历史之后也不会变小。原因很可能是路径 log-prob 由 56 个 token 相加，π0 的 flow 动作对数似然对参数没这么敏感。
**教训**：lr 不能直接照搬别的模型的配置，要先用逐 mini-batch 的 KL 记录量一下"一次更新走多远"。

### run2（`libero_spatial_ppo_ddvla-20261105-201319`，lr 1e-6，不做预热；20:13 起运行）

| epoch | mb0 | mb1 | mb2 | mb3 | 在线成功率 | explained variance |
|---|---|---|---|---|---|---|
| 1 | 0 | 0.105（clip 7%） | 0.125（13%） | 0.140（16%） | 82.6% | −0.76 |
| 2 | **0（同步检查通过）** | | | | | |

- 每个 epoch 15.6 分钟，48 个 epoch 预计 12.2 小时（明早 8:30 左右结束）。显存峰值 71.5 GB/卡。
- 每 4 个 epoch 存盘并评测 Spatial，结果在 `runs/eval/libero_spatial_ppo_ddvla-20261105-201319-step<N>/summary.txt`；评测日志在运行目录下的 `eval_watch.log`。
- 要盯的指标：
  - 在线成功率（`success_once`）和每 4 个 epoch 的评测；
  - KL 和 clip 比例，各 epoch 的 mb3 应保持在 0.2 左右；
  - explained variance，value 从 0 开始学，应逐步升到正值；
  - 熵：贪心只有 59%，策略过快变得确定可能有害。
- 挑甜点 checkpoint 的方法：先从曲线上挑候选，每个候选评 3 遍（1500 局）再比。
