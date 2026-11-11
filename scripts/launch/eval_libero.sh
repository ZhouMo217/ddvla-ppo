#!/bin/bash
# LIBERO 标准协议评测（环境 B，经 RLinf）：每个 suite 10 任务 × 50 个初始状态 = 500 个 episode。
#
#   usage: bash scripts/launch/eval_libero.sh <checkpoint_dir> <ddvla|oft_discrete|flow> [suite ...]
#     suite: spatial object goal 10（默认四个都评）
#
#   ddvla         E0 / E1：<mask> 输入，K=NUM_STEPS（默认 2），按 TEMP 采样（默认 1.0，DDVLA 官方评测的做法）
#   oft_discrete  E-1：动作位置输入置零，K=1，贪心（OpenVLA-OFT 离散 token 评测的做法）
#   flow          flow 线：OpenVLA + GR00T flow 头，确定性 NUM_STEPS 步 Euler（默认 4；noise_method 保留
#                 ReinFlow 噪声网但不注入）。用 configs/eval_libero_flow.yaml。
#
# 环境变量：
#   GPUS=all          物理 GPU 编号（如 4-7）或 all；RLinf 不看外部的 CUDA_VISIBLE_DEVICES，不要设它
#   NUM_ENVS=96       并行环境数，须能被 GPU 数×PIPE_STAGES 整除（4 卡实测 96 比 192 快）
#   提速开关默认全开：4 卡 spatial 评测循环 15:00 → 4:09，成功率在噪声内（2026-11-04，见 docs/notes/eval_speed.md）；
#   设 FAST_SETTLE=0 FAST_SCHED=0 HARD_RESET=True PIPE_STAGES=1 可回到 RLinf 原始行为
#   NUM_STEPS / TEMP  覆盖去噪轮数与采样温度（TEMP<=0 为贪心）；flow 分支 NUM_STEPS 是 Euler 步数（默认 4）
#   VOCAB=bins        bins：只在 256 个动作 bin 上采样（action_vocab_only=True）；full：全词表（DDVLA 原行为）
#   CHOICE_TEMP=1.0   位置选择的 Gumbel 噪声强度（DDVLA 为 1.0；0 = 按置信度确定性地选位置）
#   PPO_CKPT=<.../checkpoints/global_step_N/actor/model_state_dict/full_weights.pt>
#                     评 PPO checkpoint：<checkpoint_dir> 仍给 SFT 起点（E0），按训练时的 LoRA 结构与 value head
#                     搭模型后载入这份完整权重（RLinf runner.ckpt_path）
#   PPO_LORA_RANK=32  训练时的 LoRA rank；全参数训练的 checkpoint 设 0
#   PRECISION=bf16    推理精度（rollout.model.precision）；fp16 训练的 checkpoint 设 fp16，与训练 rollout 一致
#   TIMING=1          逐 chunk 计时写到 <suite>/timing/（python -m ddvla_ppo.eval_timing <dir> 汇总）
#   FAST_SETTLE=1     1：开局等待步不渲染（只渲染最后一步，物理与返回观测不变）
#   FAST_SCHED=1      1：重置时优先给同任务的初始状态（免重建环境）；整组环境跑完后跳过仿真与推理
#   PIPE_STAGES=2     >1：每个 env worker 的环境分成几批，仿真一批时推理另一批（rollout.pipeline_stage_num）
#   HARD_RESET=False  False：robosuite 软重置（不重建仿真与渲染器；初始状态随后由 set_init_state 整体覆盖）
#
# 每次评测让 RLinf 在自己的临时目录里起本地 Ray（不连本机已有的集群），结束时只清理它，
# 所以可以同时跑多组（各用不同的 GPUS）。RLinf 默认的 address="auto" 会连上本机任意已有集群。
#   RUN_NAME          默认 <checkpoint 名>-<分支>-<时间>
#
# 输出：runs/eval/<RUN_NAME>/<suite>/{run.log,episodes/*.jsonl}，汇总写 summary.json 并打印逐 suite、逐任务成功率。
set -e
CKPT=$(realpath ${1:?usage: eval_libero.sh <checkpoint_dir> <ddvla|oft_discrete> [suite ...]})
BRANCH=${2:?usage: eval_libero.sh <checkpoint_dir> <ddvla|oft_discrete> [suite ...]}
shift 2
SUITES=${*:-spatial object goal 10}
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo

if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
    echo "CUDA_VISIBLE_DEVICES is ignored by RLinf; choose GPUs with GPUS=<a-b|all> and unset CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
EVAL_CONFIG=eval_libero
EVAL_MODULE=ddvla_ppo.eval_embodied
MODEL_EXT=ddvla_ppo.rlinf_ext
case $BRANCH in
    ddvla)        ACTION_INPUT=mask;  NUM_STEPS=${NUM_STEPS:-2}; TEMP=${TEMP:-1.0} ;;
    oft_discrete) ACTION_INPUT=zeros; NUM_STEPS=${NUM_STEPS:-1}; TEMP=${TEMP:--1} ;;
    flow)         ACTION_INPUT=zeros; NUM_STEPS=${NUM_STEPS:-4}; TEMP=${TEMP:--1}
                  EVAL_CONFIG=eval_libero_flow; EVAL_MODULE=openvla_flow.eval_embodied
                  MODEL_EXT=openvla_flow.rlinf_ext ;;
    *) echo "unknown branch $BRANCH (expected ddvla, oft_discrete or flow)" >&2; exit 1 ;;
esac
if [ "$BRANCH" = flow ]; then
    # The flow model ignores the discrete-decode knobs; it needs its Euler step count instead.
    MODEL_FLAGS="rollout.model.denoise_steps=$NUM_STEPS"
else
    case ${VOCAB:-bins} in
        bins) VOCAB_ONLY=True ;;
        full) VOCAB_ONLY=False ;;
        *) echo "unknown VOCAB=$VOCAB (expected bins or full)" >&2; exit 1 ;;
    esac
    CHOICE_TEMP=${CHOICE_TEMP:-1.0}
    MODEL_FLAGS="rollout.model.action_input=$ACTION_INPUT rollout.model.num_denoise_steps=$NUM_STEPS rollout.model.action_vocab_only=$VOCAB_ONLY +rollout.model.choice_temperature=$CHOICE_TEMP"
fi
PPO_FLAGS=""
if [ -n "$PPO_CKPT" ]; then
    PPO_CKPT=$(realpath $PPO_CKPT)
    [ -f "$PPO_CKPT" ] || { echo "PPO_CKPT not found: $PPO_CKPT" >&2; exit 1; }
    # Must match the training config's actor.model so the state dict keys line up (strict load_state_dict):
    # PPO_LORA_RANK=32 for the LoRA runs (libero4 / libero10), 0 for full-parameter runs (libero_spatial).
    if [ "$BRANCH" = flow ]; then PPO_LORA_RANK=${PPO_LORA_RANK:-0}; else PPO_LORA_RANK=${PPO_LORA_RANK:-32}; fi
    if [ "$PPO_LORA_RANK" = 0 ]; then
        LORA_FLAGS="rollout.model.is_lora=False"
    else
        LORA_FLAGS="rollout.model.is_lora=True ++rollout.model.lora_rank=$PPO_LORA_RANK ++rollout.model.lora_path=null"
    fi
    PPO_FLAGS="runner.ckpt_path=$PPO_CKPT $LORA_FLAGS rollout.model.add_value_head=True ++rollout.model.value_type=chunk_level"
fi
[ -f $CKPT/config.json ] || { echo "no config.json in $CKPT" >&2; exit 1; }
ls $CKPT/proprio_projector*checkpoint.pt > /dev/null 2>&1 || { echo "no proprio_projector*checkpoint.pt in $CKPT" >&2; exit 1; }

export DDVLA_EVAL_GPUS=${GPUS:-all}
NUM_ENVS=${NUM_ENVS:-96}
RUN_NAME=${RUN_NAME:-$(basename $CKPT)-$BRANCH-$(date +%Y%m%d-%H%M%S)}
OUT=$ROOT/runs/eval/$RUN_NAME
mkdir -p $OUT

source $ROOT/scripts/net_env.sh
source $ROOT/RLinf/.venv/bin/activate
export EMBODIED_PATH=$ROOT/RLinf/examples/embodiment
export PYTHONPATH=$ROOT/src:$ROOT/RLinf:$PYTHONPATH
export RLINF_EXT_MODULE=$MODEL_EXT
export ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS=${LP_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONFAULTHANDLER=1
export DDVLA_FAST_SETTLE=${FAST_SETTLE:-1} DDVLA_EVAL_FAST_SCHED=${FAST_SCHED:-1}
# Loop length in episodes of max length per env. Each env runs ~ceil(500/NUM_ENVS) episodes, but whichever env
# finishes first takes the next state, so the worst case is about one more. With FAST_SCHED the idle tail costs
# almost nothing, so be generous there; without it every extra chunk is simulated and rendered.
if [ "${FAST_SCHED:-1}" = 1 ]; then LOOP_EPISODES=$(( (500 + NUM_ENVS - 1) / NUM_ENVS + 2 )); else LOOP_EPISODES=6; fi

{
    echo "ddvla-ppo $(git -C $ROOT rev-parse HEAD)$(git -C $ROOT diff --quiet || echo ' (dirty)')"
    echo "RLinf     $(git -C $ROOT/RLinf rev-parse HEAD)"
    echo "checkpoint=$CKPT branch=$BRANCH num_steps=$NUM_STEPS temperature_eval=$TEMP"
    echo "config=$EVAL_CONFIG branch=$BRANCH model_flags=$MODEL_FLAGS"
    echo "ppo_ckpt=${PPO_CKPT:-none} ppo_lora_rank=${PPO_LORA_RANK:-n/a} precision=${PRECISION:-bf16}"
    echo "fast_settle=${FAST_SETTLE:-1} fast_sched=${FAST_SCHED:-1} hard_reset=${HARD_RESET:-False} pipe_stages=${PIPE_STAGES:-2}"
    echo "gpus=$DDVLA_EVAL_GPUS num_envs=$NUM_ENVS suites=$SUITES"
} > $OUT/versions.txt
cat $OUT/versions.txt

# Private Ray cluster for this run (see ddvla_ppo.eval_embodied): RLinf starts a local Ray in this temp dir
# instead of attaching to whatever cluster already runs on the machine. Short path: Ray's unix socket paths
# must stay under 107 chars. On exit, kill only processes started from this dir (never `ray stop`).
# Workers mmap runner.ckpt_path instead of each holding a full copy (src/ddvla_ppo/mmap_load.py): a 30 GB fp32
# PPO checkpoint x 8 workers next to a running training ran the host out of RAM on 2026-11-05.
export DDVLA_EVAL_MMAP_LOAD=1
RAY_TMP=$(mktemp -d /tmp/rayev_XXXXXX)
export DDVLA_RAY_TMPDIR=$RAY_TMP
cleanup_ray() { pkill -TERM -f -- "$RAY_TMP" 2>/dev/null || true; sleep 3; pkill -9 -f -- "$RAY_TMP" 2>/dev/null || true; }
trap cleanup_ray EXIT
echo "private ray temp_dir=$RAY_TMP" | tee -a $OUT/versions.txt

cd $ROOT/RLinf
for s in $SUITES; do
    case $s in
        spatial) SUITE=libero_spatial; MAX=256 ;;
        object)  SUITE=libero_object;  MAX=320 ;;
        goal)    SUITE=libero_goal;    MAX=320 ;;
        10|long) SUITE=libero_10;      MAX=512 ;;
        *) echo "unknown suite $s (expected spatial object goal 10)" >&2; exit 1 ;;
    esac
    D=$OUT/$SUITE
    mkdir -p $D
    echo "=== $SUITE (max_episode_steps=$MAX) -> $D"
    [ -n "$TIMING" ] && export DDVLA_EVAL_TIMING_DIR=$D/timing
    DDVLA_EVAL_EPISODES_DIR=$D/episodes DDVLA_EVAL_SUITE=$SUITE \
    python -m $EVAL_MODULE \
        --config-path $ROOT/configs --config-name $EVAL_CONFIG \
        runner.logger.log_path=$D \
        env.eval.task_suite_name=$SUITE \
        env.eval.total_num_envs=$NUM_ENVS \
        env.eval.max_episode_steps=$MAX \
        env.eval.max_steps_per_rollout_epoch=$((LOOP_EPISODES * MAX)) \
        rollout.pipeline_stage_num=${PIPE_STAGES:-2} \
        rollout.model.model_path=$CKPT \
        rollout.model.precision=${PRECISION:-bf16} \
        rollout.model.unnorm_key=${SUITE}_no_noops \
        rollout.sampling_params.temperature_eval=$TEMP \
        $MODEL_FLAGS \
        +env.eval.init_params.hard_reset=${HARD_RESET:-False} \
        $PPO_FLAGS \
        2>&1 | tee $D/run.log
    [ ${PIPESTATUS[0]} -eq 0 ] || { echo "evaluation of $SUITE failed, see $D/run.log" >&2; exit 1; }
done

python -m ddvla_ppo.eval_summary $OUT | tee $OUT/summary.txt
