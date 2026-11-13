#!/bin/bash
# SFT on the four LIBERO suites combined (libero_4_task_suites_no_noops), environment A.
#
#   usage: bash scripts/launch/sft_libero4.sh <ddvla|oft_discrete|flow> [extra finetune.py args...]
#
#   ddvla         E0:  DDVLA discrete diffusion (actions randomly replaced by <mask>, CE on masked tokens)
#   oft_discrete  E-1: OpenVLA-OFT discrete tokens, one parallel pass (action inputs zeroed, CE on all 56)
#   flow          OpenVLA backbone + GR00T flow-matching head (src/openvla_flow). Not a discrete branch:
#                 finetune.py's L1-regression path builds the head, and FLOW_HEAD=1 swaps in the flow
#                 loss / split learning rates / (full-parameter) gradient checkpointing and saver.
#
# All branches share data, base weights and the settings below; the action generation differs. Settings
# (override through the environment):
#   CUDA_VISIBLE_DEVICES  GPUs to use (torchrun honours it); default: all GPUs on the machine
#   GLOBAL_BATCH=64       total batch; per-GPU batch = GLOBAL_BATCH / #GPUs (no gradient accumulation:
#                         finetune.py checks save/stop per micro batch, so accumulation > 1 saves repeatedly)
#   MAX_STEPS=50000       optimizer steps
#   SAVE_FREQ=5000        checkpoint every N steps (merged LoRA model, ~15 GB each)
#   LR=5e-4               peak learning rate (OFT/DDVLA LoRA recipe)
#   LR_SCHEDULE=step      step: official MultiStepLR, x0.1 at DECAY_STEP (default 2/3 of MAX_STEPS)
#                         cosine: linear warmup COSINE_WARMUP (default 5% of MAX_STEPS) then cosine to MIN_LR (5e-6)
#   RUN_NAME              default: <branch>-libero4-<date>
#   WANDB_PROJECT=ddvla-ppo-sft  SwanLab project; smokes go to ddvla-ppo-debug
#   BASE_MODEL=~/openvla-7b  base weights copied into the run's base_model (all branches)
#   flow branch only:
#   USE_LORA=False        False (default): full-parameter training; True: LoRA as in the other branches
#   HEAD_LR=1e-4          action head rate; LR defaults to it (the cosine schedule is relative to it)
#   BACKBONE_LR=0         0 (default): VLM frozen, head-only training (openpi's train_expert_only);
#                         >0 unfreezes the VLM and trains it together with the head
#   GRADIENT_CHECKPOINTING=0  only needed when the VLM is unfrozen (BACKBONE_LR>0)
#   FLOW_ACTION_HORIZON=8 FLOW_STATE_DIM=8 FLOW_DENOISE_STEPS=4  action head shape
#
#   flow output: <run>/<run>--<step>_chkpt/ (full model + proprio_projector--*.pt + action_head--*.pt),
#   loadable by RLinf's `model_type: openvla_flow` builder.
#
# Outputs: runs/sft/<RUN_NAME>/ (base_model/, checkpoints, train.log, versions.txt); SwanLab project ddvla-ppo-sft.
set -e
BRANCH=${1:?usage: sft_libero4.sh <ddvla|oft_discrete> [extra args]}
shift
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
DDVLA=$ROOT/third_party/DiscreteDiffusionVLA

case $BRANCH in
    ddvla)        GEN_FLAGS="--use_discrete_diffusion True --use_l1_regression False --use_diffusion False"
                  DEFAULT_USE_LORA=True ;;
    oft_discrete) GEN_FLAGS="--use_discrete_diffusion False --use_l1_regression False --use_diffusion False"
                  DEFAULT_USE_LORA=True ;;
    flow)         GEN_FLAGS="--use_discrete_diffusion False --use_l1_regression True --use_diffusion False"
                  DEFAULT_USE_LORA=False
                  export FLOW_HEAD=1 ;;
    *) echo "unknown branch $BRANCH (expected ddvla, oft_discrete or flow)" >&2; exit 1 ;;
esac
USE_LORA=${USE_LORA:-$DEFAULT_USE_LORA}

if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
else
    NGPU=$(nvidia-smi -L | wc -l)
fi
if [ "$BRANCH" = flow ]; then
    MAX_STEPS=${MAX_STEPS:-30000}
    SAVE_FREQ=${SAVE_FREQ:-1000}
    GLOBAL_BATCH=${GLOBAL_BATCH:-64}
    LR=${LR:-1e-4}
    LR_SCHEDULE=${LR_SCHEDULE:-cosine}
    MIN_LR=${MIN_LR:-1e-6}
    HEAD_LR=${HEAD_LR:-$LR}
    # openpi reference: train_expert_only -> the VLM stays frozen, only the flow head trains.
    BACKBONE_LR=${BACKBONE_LR:-0}
    GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-0}
    export HEAD_LR BACKBONE_LR GRADIENT_CHECKPOINTING
    export FLOW_ACTION_HORIZON=${FLOW_ACTION_HORIZON:-8}
    export FLOW_STATE_DIM=${FLOW_STATE_DIM:-8}
    export FLOW_DENOISE_STEPS=${FLOW_DENOISE_STEPS:-4}
else
    MAX_STEPS=${MAX_STEPS:-50000}
    SAVE_FREQ=${SAVE_FREQ:-5000}
    GLOBAL_BATCH=${GLOBAL_BATCH:-64}
    LR=${LR:-5e-4}
    LR_SCHEDULE=${LR_SCHEDULE:-step}
    MIN_LR=${MIN_LR:-5e-6}
fi
[ $((GLOBAL_BATCH % NGPU)) -eq 0 ] || { echo "GLOBAL_BATCH=$GLOBAL_BATCH not divisible by $NGPU GPUs" >&2; exit 1; }
PER_GPU=$((GLOBAL_BATCH / NGPU))
DECAY_STEP=${DECAY_STEP:-$((MAX_STEPS * 2 / 3))}
COSINE_WARMUP=${COSINE_WARMUP:-$((MAX_STEPS / 20))}
RUN_NAME=${RUN_NAME:-$BRANCH-libero4-$(date +%Y%m%d-%H%M%S)}
RUN_DIR=$ROOT/runs/sft/$RUN_NAME
mkdir -p $RUN_DIR

# finetune.py rewrites config.json and copies its modeling files into --vla_path, so give each run its own
# base directory: small files are real copies, the weight shards are symlinks to the shared base model.
BASE_MODEL=${BASE_MODEL:-$ROOT/models/openvla-7b}
BASE=$RUN_DIR/base_model
if [ ! -d $BASE ]; then
    mkdir -p $BASE
    for f in $BASE_MODEL/*; do
        case $f in
            *.safetensors) ln -s $f $BASE/ ;;
            *) cp $f $BASE/ ;;
        esac
    done
fi

source $ROOT/scripts/net_env.sh
source $DDVLA/.venv/bin/activate
export PYTHONPATH=$ROOT/src:$PYTHONPATH
# swanlab 0.6.1 creates ~/.swanlab at import time with a bare os.mkdir; every torchrun rank imports it,
# so a fresh container loses the race with FileExistsError. Create it once before the ranks start.
mkdir -p "$HOME/.swanlab"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# 16 per GPU on 4 H200 peaks near 130 of 141 GB (nvidia-smi, 2026-11-02 smoke); reduce fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export SWANLAB_LOG_DIR=$RUN_DIR/swanlog
# Per-run module cache: every run's base dir is called base_model, so a shared cache would mix them.
export HF_MODULES_CACHE=$RUN_DIR/hf_modules

# Do in one process what finetune.py's main rank does at startup (DDVLA's model code into the base dir,
# auto_map in config.json), then import every dynamic module (config, model, processor) once. Otherwise all torchrun ranks copy the
# same file into the module cache at the same time and one can import a half-written copy.
cp $DDVLA/prismatic/extern/hf/{modeling,configuration,processing}_prismatic.py $BASE/
python - "$BASE" <<'PY'
import json, sys
from transformers.dynamic_module_utils import get_class_from_dynamic_module
base = sys.argv[1]
p = f"{base}/config.json"
c = json.load(open(p))
c["auto_map"] = {"AutoConfig": "configuration_prismatic.OpenVLAConfig",
                 "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction"}
json.dump(c, open(p, "w"), indent=2)
for ref in ("configuration_prismatic.OpenVLAConfig", "modeling_prismatic.OpenVLAForActionPrediction",
            "processing_prismatic.PrismaticImageProcessor", "processing_prismatic.PrismaticProcessor"):
    get_class_from_dynamic_module(ref, base)
print("base model dir prepared:", base)
PY

if [ "$LR_SCHEDULE" = cosine ]; then
    SCHED_FLAGS="--lr_schedule cosine --cosine_warmup_steps $COSINE_WARMUP --min_lr $MIN_LR"
else
    SCHED_FLAGS="--lr_schedule step --num_steps_before_decay $DECAY_STEP"
fi

{
    echo "ddvla-ppo $(git -C $ROOT rev-parse HEAD)$(git -C $ROOT diff --quiet || echo ' (dirty)')"
    echo "DDVLA     $(git -C $DDVLA rev-parse HEAD)$(git -C $DDVLA diff --quiet || echo ' (dirty)')"
    echo "branch=$BRANCH gpus=${CUDA_VISIBLE_DEVICES:-all} ngpu=$NGPU per_gpu_batch=$PER_GPU global_batch=$GLOBAL_BATCH"
    echo "max_steps=$MAX_STEPS lr=$LR schedule=$LR_SCHEDULE decay_step=$DECAY_STEP cosine_warmup=$COSINE_WARMUP min_lr=$MIN_LR"
    if [ "$BRANCH" = flow ]; then
        echo "flow: use_lora=$USE_LORA head_lr=$HEAD_LR backbone_lr=$BACKBONE_LR grad_ckpt=$GRADIENT_CHECKPOINTING"
        echo "flow: horizon=$FLOW_ACTION_HORIZON state_dim=$FLOW_STATE_DIM denoise_steps=$FLOW_DENOISE_STEPS base_model=$BASE_MODEL"
    fi
    echo "extra: $*"
} > $RUN_DIR/versions.txt
cat $RUN_DIR/versions.txt

cd $DDVLA
torchrun --standalone --nnodes 1 --nproc-per-node $NGPU $ROOT/scripts/launch/sft_finetune_entry.py \
    --vla_path $BASE \
    --data_root_dir $ROOT/data/modified_libero_rlds \
    --dataset_name libero_4_task_suites_no_noops \
    --run_root_dir $RUN_DIR \
    $GEN_FLAGS \
    --use_film False \
    --num_images_in_input 2 \
    --use_proprio True \
    --batch_size $PER_GPU \
    --grad_accumulation_steps 1 \
    --learning_rate $LR \
    $SCHED_FLAGS \
    --max_steps $MAX_STEPS \
    --save_freq $SAVE_FREQ \
    --save_latest_checkpoint_only False \
    --image_aug False \
    --use_lora $USE_LORA \
    --lora_rank ${LORA_RANK:-32} \
    --wandb_project ${WANDB_PROJECT:-ddvla-ppo-sft} \
    --run_id_override $RUN_NAME \
    "$@" 2>&1 | tee -a $RUN_DIR/train.log
exit ${PIPESTATUS[0]}
