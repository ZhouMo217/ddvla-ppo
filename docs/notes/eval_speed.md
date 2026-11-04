# LIBERO 评测提速（2026-11-04）

测法：E0 50k，K=2，libero_spatial 一个 suite，GPU 0–3，`TIMING=1` 逐 chunk 计时（`src/ddvla_ppo/eval_timing.py`，
`python -m ddvla_ppo.eval_timing <suite>/timing` 汇总）。下表是评测循环用时（不含约 1–2 分钟的模型加载）。

| 设置 | 用时 | 成功率 |
|---|---|---|
| 基线（RLinf 原始行为） | 15:00 | 97.6 |
| + `FAST_SETTLE` + 软重置 | 11:15 | 96.6 |
| + `FAST_SCHED` | 5:02 | 96.8 |
| + `PIPE_STAGES=2` | **4:09** | 96.8 |
| 同上，`NUM_ENVS=192` | 4:28 | 97.6 |

成功率都在评测噪声内（同设置两次差可达 0.8 个点，见 `eval_matrix_e0.md`）；每次都恰好 500 个不重复初始状态。
现已设为 `eval_libero.sh` 默认；`FAST_SETTLE=0 FAST_SCHED=0 HARD_RESET=True PIPE_STAGES=1` 回到原始行为。

## 基线时间花在哪（每个 env worker，24 个环境）

- 重置约 490 s：RLinf 的初始状态池按任务交错，几乎每次自动重置都换任务、重建 MuJoCo 环境（2–4 s）；robosuite 硬重置
  约 2.5 s；开局 10 步等待每步都渲染（约 2.7 s，OSMesa 渲染占单步 95%：285 ms vs 物理 15 ms）。一个环境重置时同 worker
  其余 23 个都在等。
- 尾部空转约 220 s：第 90 个 chunk 后所有环境都没有初始状态可领，循环仍跑满 192 个 chunk，照样仿真、渲染、推理。
- 推理每 chunk 约 1.4 s（K=2 两遍前向，batch 24；其中图像/文本预处理约 0.34 s）。

## 各项改动（`src/ddvla_ppo/libero_speed.py`，经 `rlinf_ext` 按环境变量安装，不改 RLinf）

- `FAST_SETTLE=1`：开局等待只渲染最后一步；物理与返回观测不变。
- `HARD_RESET=False`：robosuite 软重置（0.3 s vs 2.5 s）；初始状态随后由 `set_init_state` 整体覆盖。
- `FAST_SCHED=1`：
  - 同任务优先：只重排剩余初始状态，让刚结束的环境尽量拿同任务的状态，免重建环境；评哪些、各一次不变（单测里任务切换 426 → <100）。
  - 空转跳过：worker 的池用完且所有环境都结束后，不再仿真，观测打标记，策略直接返回零动作不做前向（空转 chunk 2 s → 0.07 s）。
    循环长度相应放宽为 ceil(500/环境数)+2 个最长 episode。
- `PIPE_STAGES=2`（RLinf `rollout.pipeline_stage_num`）：每个 worker 的环境分两批，仿真一批时推理另一批。

## 注意

- 评测脚本运行期间不要修改它：bash 边执行边读脚本，改动会让它读错位置（一次收尾报错即此原因，数据未受影响）。
- `FAST_SCHED` 只用于评测；PPO rollout 不能跳过环境，同任务优先也会改变训练采样的任务分布，用于训练前需单独考虑。
- 环境数 192 未更快：CPU 渲染与推理 batch 变大互相抵消。
