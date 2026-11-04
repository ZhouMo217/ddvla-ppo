# E0 解码评测矩阵

目的：在第一个正式 PPO 之前，用同一个 E0 权重（`runs/sft/E0-ddvla-libero4-20261103-1435/...--50000_chkpt`）定下两件事：
采样词表（`action_vocab_only`，backlog 第 8 条）和 PPO 用的去噪步数 K（backlog 第 9 条 “K=2 起点质量”）；
并顺带复现 DDVLA 官方评测设置（K=12、全词表、温度 1.0 采样）。

启动：`bash scripts/launch/eval_matrix_e0.sh <E0 checkpoint>`，两条队列并行（a：GPU 0–3，b：GPU 4–7），
每组 4 个 suite × 500 episode。每次评测用自己的私有 Ray（`DDVLA_RAY_TMPDIR`，见 `src/ddvla_ppo/eval_embodied.py`）。

## 解码的三处随机性（`src/ddvla_ppo/decoding.py`）

- token：温度 `TEMP` 的 softmax 采样；`TEMP<=0` 为 argmax。
- 位置：置信度 = 采中 token 的 log 概率 + `CHOICE_TEMP × (1 − 进度)` × Gumbel 噪声；决定每轮先固定哪些位置。
- 词表：`bins` 只在 256 个动作 bin 上归一化；`full` 为全词表（DDVLA 原行为，非动作 id 被 clip 到边界 bin）。

DDVLA 官方评测（`modeling_prismatic.py:1180`、`discrete_flow/parallel_decode.py`）：K=12、`multinomial` 采样（温度 1.0）、
`choice_temperature=1.0`、全词表、cosine 调度、无 remask。SFT 训练是全词表交叉熵，与这里的解码选项无关。

## 噪声尺度

每组 2000 个 episode，成功率约 95% 时平均值标准误约 0.5 个点；两组差 1–1.5 个点以内视为分不出高低。g0 是已有 K=2 组的原样重跑，用来实测这一噪声。

## 矩阵与结果

| 优先级 | 组 | 队列 | K | 词表 | token | 位置噪声 | spatial | object | goal | long | 平均 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | 已有（2026-11-04） | — | 2 | bins | 采样 1.0 | 1.0 | 97.0 | 99.4 | 96.0 | 89.6 | 95.5 |
| P1 | g0 重跑 | b | 2 | bins | 采样 1.0 | 1.0 | 96.6 | 99.2 | 96.6 | 90.4 | 95.7 |
| P1 | g1 | a | 2 | full | 采样 1.0 | 1.0 | 96.4 | 99.6 | 96.4 | 91.6 | 96.0 |
| P1 | g2 官方 | a | 12 | full | 采样 1.0 | 1.0 | 96.4 | 99.0 | 94.8 | 89.6 | 94.9 |
| P2 | g6 | b | 12 | bins | 采样 1.0 | 1.0 | 96.2 | 99.0 | 95.8 | 90.8 | 95.4 |
| P2 | g3 | b | 1 | bins | 采样 1.0 | 1.0 | | | | | |
| P2 | g4 | b | 4 | bins | 采样 1.0 | 1.0 | | | | | |
| P2 | g5 | a | 8 | bins | 采样 1.0 | 1.0 | | | | | |
| P3 | g7 | a | 1 | bins | 贪心 | — | | | | | |
| P3 | g8 | b | 2 | bins | 贪心 | 0 | | | | | |

参照：E-1（OFT 离散，K=1 贪心，零输入）50k：96.4 / 98.2 / 96.0 / 90.4，平均 95.2。

## 判断规则（结果出来前定下）

- 词表：g1 与 K=2 bins（已有、g0）差在 1 个点内 → 保留 `bins`（现方案）；`full` 明显更低更应保留 `bins`；只有 `full` 明显更高才重新讨论。E0/E1/E2 用同一设置。
- K：K=2 与曲线最高点差在 1 个点内 → PPO 保持 K=2（对齐 dVLA-RL，rollout 最便宜）；差 2 个点以上 → 考虑 K=4。
- P3 不影响 PPO 决定：g7 对照 E-1（同构解码，比较训练目标），g8 给出“采样本身的损失”，作为拆解 PPO 收益的参照。

## 结论（2026-11-04，g0/g1/g2/g6 完成后矩阵暂停，先做评测提速）

- 评测噪声：同设置两次（已有 / g0）平均差 0.2 个点，单 suite 最多差 0.8。
- 词表：K=2 时 full 96.0 vs bins 95.5/95.7；K=12 时 full 94.9 vs bins 95.4；都在噪声内 → 保留 `bins`。
- K：K=12（94.9 / 95.4）不比 K=2（95.5–96.0）好 → PPO 用 K=2。官方设置（g2）94.9%，与 DDVLA 论文约 96.3% 接近。
- libero_10 任务 6、8 在所有设置下都是 33–42/50。
- 未跑：g3 K=1、g4 K=4、g5 K=8、g7/g8 贪心；不影响 PPO 决定，提速后作为分析材料补跑（`eval_matrix_e0.sh <ckpt> both g3-K1-bins ...`）。
