# results

README 里的图、表与评测摘要。**只放小体积、能说明结论的东西**；完整的 run 目录（checkpoint 113 GB/个、日志、tensorboard）不在 git 里，留在实验机上。

```
results/
├── figures/                      # 由 scripts/diag/plot_results.py 生成（light/dark 两套 + light SVG）
│   ├── spatial_ppo_curves_{light,dark}.png/.svg   # 每 epoch 的 Spatial 成功率（两个起点）
│   └── start_vs_final_{light,dark}.png/.svg       # 起点 → 终点的 dumbbell 对比
├── data/                         # 图背后的数字（CSV）
│   ├── weak_start_96ep_metrics.csv   # 逐 epoch：online success、ratio_abs、approx_kl、lr
│   ├── eval_checkpoints.csv          # 每次 500 局评测：run、epoch、success_rate
│   └── start_vs_final.csv
├── runs/<run>/                   # 每个保留 run 的元数据
│   ├── versions.txt              #   当次启动的覆盖参数与 git revision
│   ├── config.yaml               #   当时的 Hydra 配置快照
│   └── eval_watch.log            #   训练中每次自动评测的汇总
└── evals/<run or baselines>/stepNNN/  # 评测摘要（summary.json / summary.txt），不含逐 episode 明细
```

## 数字从哪来

- **online success**（`*_metrics.csv` 的 `success_once`）：训练中 rollout 的 512 条轨迹的按任务加权成功率，是训练信号，不是最终指标。
- **评测**（`eval_checkpoints.csv`、`evals/`）：LIBERO 标准协议，每个 suite 10 任务 × 50 个初始状态 = 500 局，单次评测；评测噪声约 ±0.65。
- 每个 run 的评测点：弱起点 96 epoch 那个每 4 epoch 一次（step 4…96）；好起点那个只有 step 28/32（run 在 32 之后中断）。

## 重新生成

```bash
# 需要实验机上的 runs/（metrics.log + runs/eval/*/summary.json）
RLinf/.venv/bin/python scripts/diag/plot_results.py
```

脚本里写死了两个 run 的目录名与配色；换 run 时改 `WEAK` / `GOOD` 与 `start_vs_final()` 里的数据（现在 CSV 是留档，脚本不做单向同步 —— 重跑会覆盖）。
