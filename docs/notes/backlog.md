# 待办备忘录

按“什么时候必须处理”排列。处理完的条目移到文末“已完成”，写明日期和结论。

## P2 开始前（解码与重算）

- [x] **batch 版解码**（已完成，见文末）：DDVLA `parallel_decode.py:89` 的 `.item()` 只支持 batch=1（DDVLA 官方评测本来就是单环境）。在我们自己的模块里重写成按样本向量化的版本，固定种子与原实现在 batch=1 上逐 token 对拍。
- [x] **采样支持集（已做成 `DecodeConfig.action_vocab_only`，待 E0 权重后测两种设置的成功率再冻结）（做成配置开关，默认只在 256 个动作 bin 上采样）**：在我们自己的解码与重算函数里读同一个配置项（如 `action_vocab_only: bool`）；为 True 时 softmax 前把非动作 id 的 logits 置 −inf（与 RLinf OFT `openvla_oft_action_model.py` 的做法相同），为 False 时沿用 DDVLA 原行为（32000 个 id，非动作 id 压到边界 bin）。不改 DDVLA 仓库、不重训。两种设置都测 E0（K=2），在 E0 正式评测和第一个正式 PPO run 之前冻结；E0/E1/E2 必须同一设置。
- [ ] **K=2 起点质量**：已定对齐 dVLA-RL 用 K=2。先在 Spatial 上测 SFT 起点在 K=2 与 K=12 下的成功率并记录差距。
- [ ] **动作位置的输入嵌入**：RLinf OFT 的 `_build_embedding` 把动作位置嵌入置零（单次并行解码）；DDVLA 用 `<mask>`（id 32001）的嵌入和已解码 token 的嵌入。新模型要按 DDVLA 方式构造。

## 移植到 RLinf 时

- [ ] **本体状态（proprio）**：DDVLA 用 8 维 proprio，经 `proprio_projector` 投影成 1 个 token；RLinf OFT 配置默认 `use_proprio: False`。需加载投影器权重、按相同位置拼接，并确认 RLinf LIBERO 封装输出的 state 定义与 DDVLA 训练数据一致。
- [ ] **按 suite 反归一化**：四 suite 混合（`libero_4_task_suites_no_noops`）每个 suite 各有一套 q01/q99；RLinf 配置只有一个 `unnorm_key`。适配器需按任务所属 suite 选择。
- [ ] **padding 与位置编号对拍**：RLinf 把 prompt 左补到 128，并把 BOS 挪回第 0 位，pad 落在图像 patch 与 prompt 之间；位置编号用 `attention_mask.cumsum − 1` 跳过 pad。理论上与 DDVLA 无 pad 时等价，需在环境 A/B 用同一观测对拍 logits 确认。
- [x] **环境 B 换装 DDVLA 包**：不需要。环境 B 的 `prismatic`（moojink openvla-oft）与 DDVLA 在视觉骨干、proprio 投影、多模态拼接上代码相同，只差 mask 相关的配置字段；`ddvla` 策略继承 RLinf 的 OFT 类，mask_token_id 从 checkpoint 的 config.json 或 `model.mask_token_id` 读取。

- [ ] **SFT 关闭随机裁剪**：评测默认用 RLinf 处理器（不裁剪），所以 E0（DDVLA `finetune.py`）与 E-1（OFT 配方）的 SFT 都要加 `--image_aug False`，否则训练时看 90% 裁剪、评测时看全视野。若改回带裁剪增强的 SFT，评测就切到 `image_preprocess=ddvla`，E-1 也要用同一变换。
- [ ] **验证预处理方案 A**：E0 权重出来后，在 Spatial 上分别用 `image_preprocess=rlinf` 和 `=ddvla` 各评测一次。RLinf 没有 OpenVLA 系自己的 SFT 流程，它发布的 OFT 权重也是用 OFT 系 RLDS 管线训练的，所以 A 方案（SFT 关裁剪 + RLinf 处理器）只剩 JPEG/lanczos 与 bicubic 的差别；若两者成功率差得明显，改用 B（DDVLA 原配方：SFT 开裁剪 + `image_preprocess=ddvla`）。

- [ ] **actor micro batch 必须等于 rollout 每次前向的 batch**（2026-11-02 定位）：P3 第 2 步起 `approx_kl≈0.22`、clip 约 37%。逐参数比对确认同步后权重逐位相等；单进程实验表明 LoRA B≠0 后 bf16 结果随 GEMM 的 batch 大小变化（逐条算 vs 整批算，每 token |Δlogp| 0.11），B=0 时与 batch 无关，所以第 1 步看不出。把 `actor.micro_batch_size` 设成 `total_num_envs / rollout worker 数` 后 approx_kl 精确为 0（train 模式、autocast、gradient checkpointing、打乱顺序都不影响）。关闭 bf16 低精度归约、LoRA 改 fp32 都无效。正式配置（64 env、4/8 卡）要按同样规则设 micro batch，并在启动时校验；若显存不允许，退路是 `recompute_logprobs`（需为 ddvla 接上，多一次前向）。

- [ ] **E-1/E0 评测脚本**：E0 用 RLinf `ddvla` 策略、E-1 用 RLinf `openvla_oft`（动作位置嵌入置零，与 SFT 一致），LIBERO 标准协议（每 suite 10 任务 × 50 初始状态），按 suite 选 `unnorm_key`；先确认两种 SFT checkpoint（合并后的 LoRA + proprio 投影器）能被 RLinf 正确加载。

## 以后再考虑

- [ ] **EGL 渲染间歇性 abort**（2026-11-02，8×H200 notebook）：RLinf OFT GRPO 冒烟中，env 子进程在 `robosuite read_pixels → mujoco.mjr_readPixels` 处 `Fatal Python error: Aborted`，rollout 跑数分钟到十几分钟后出现，GPU 0、5 都发生过。NVIDIA EGL 库、vendor json、`NVIDIA_DRIVER_CAPABILITIES=all`、RLinf 的 EGL 设备映射均正常；与 RLinf issue #432 同类，此前项目也只能用 CPU 渲染。当前冒烟与评测默认 OSMesa；若要恢复 EGL，先用独立脚本在单卡上多进程长时间渲染找出触发条件（并发数、是否与 CUDA 计算同卡）。
- [ ] **前缀 KV 缓存**：双向注意力下观测 token 会看到动作 token，K 轮之间无法复用。第一版不做（论文 LIBERO 用 K=2，代价约 2 倍）。若要做，需把注意力改成“观测不看动作”并重新 SFT。
- [ ] **mujoco 版本**：环境 A 为 3.3.2，B/C 为 3.3.7，DDVLA Spatial 官方评测用 3.3.6。A/B 对拍时固定或记录。

## 已完成

- 2026-11-02 E-1/E0 SFT 脚本 `scripts/launch/sft_libero4.sh <ddvla|oft_discrete>`（环境 A，四 suite 联合 `libero_4_task_suites_no_noops`，总 batch 64、默认 5 万步、每 5000 步存、LR 5e-4、`--image_aug False`，阶梯衰减默认在 2/3 处；`LR_SCHEDULE=cosine` 开余弦，默认关）。入口 `scripts/launch/sft_finetune_entry.py` 不改 DDVLA 代码：替换调度器、wandb→SwanLab，并在加载时补一行 `model_config`（DDVLA bug：关掉 `use_discrete_diffusion` 时该变量未定义，E-1 分支无法加载）。脚本为每次运行建独立底座目录（`finetune.py` 会改写 `--vla_path` 下的 config 与模型代码）并预热动态模块缓存（否则多 rank 同时写缓存会读到半截文件）。冒烟（GPU 4–7，40 步，两分支都过，checkpoint 15G/个）：约 1.17 s/步，5 万步约 16–17 小时/分支（4 卡）；每卡 16 时 nvidia-smi 显示 126–133 GB / 141 GB，余量小，8 卡（每卡 8）更稳。

- 2026-11-02 `src/ddvla_ppo/decoding.py`：batch 版解码（置信度 Gumbel-TopK + cosine，无 remask，采样范围开关）+ teacher-forced 重算。CPU 单测 40 项（`tests/test_decoding.py`）；GPU 上在真实 DDVLA 结构（openvla-7b 底座 + `<mask>` + 随机 proprio 投影器，未训练）检查通过（`scripts/smoke/ddvla_decode_check.py`）：fp32、K=12、全词表下与 DDVLA `predict_action` 内的原 `decode` 逐 token 一致（3 个种子）；K=2、仅动作 bin 下 rollout 与重算 log-prob 在 fp32 和 bf16 都逐位相等；batch=1 单次去噪前向 bf16 约 26 ms（H200）。
- 2026-11-02 环境 A 依赖：Python 3.10 下 `tensorflow-metadata<=1.16` 要求 protobuf<4.21，wandb≥0.19 不支持 protobuf 3，固定 `wandb<0.19`（现为 0.18.7）。
- 2026-11-02 RLinf `ddvla` 策略 A/B 对拍（`scripts/smoke/ab_parity_{dump,compare}.py`，fp32，GPU 4）：同输入下动作 logits 与 DDVLA 最大差 1e-4、argmax 全一致；加 RLinf 左 padding 后不变（1.8e-4）；策略自己的预处理（RLinf 处理器 + DDVLA 图像变换）得到的 pixel_values 平均差 3e-7、logits 最大差 2.8e-3、argmax 全一致；不加 DDVLA 图像变换时 logits 最大差 14.8、argmax 只有 77% 一致；端到端 rollout 与 `default_forward` 重算的 log-prob、value 逐位相等。
- 2026-11-02 LIBERO 配置：直接调用某个 venv 的 python 而不 source 其 activate 时，LIBERO 会读 `~/.libero`，它可能指向另一个 venv 的副本（本机指向环境 C）。项目脚本已在开头按 `sys.prefix` 设置 `LIBERO_CONFIG_PATH`。
- 2026-11-02 解码规则定为：离散 mask 去噪 + 置信度 Gumbel-TopK + cosine 调度，K=2，不做二次重掩码、不用 token critic，采样只在动作 bin 上（方案 §3.1）。
