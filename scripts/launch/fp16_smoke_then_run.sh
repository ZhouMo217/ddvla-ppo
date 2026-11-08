#!/bin/bash
# fp16 + task-4-weighted spatial PPO from E0 50k: 2-epoch smoke, then (only if it passes) the real run. 2026-11-08.
#
#   nohup bash scripts/launch/fp16_smoke_then_run.sh > logs/fp16_chain-<ts>.log 2>&1 &
#
# Why: in bf16 the one-update |ratio-1| of the 56-token path log-prob has a noise floor (~0.36 from E0 50k) that hides
# the real step size; fp16 cuts it to ~0.04 (scripts/diag/bf16_noise_floor.py, logs/fp16_noise_floor.log). Task 4 holds
# most of E0 50k's spatial failures, so it gets weight 5 (src/ddvla_ppo/task_weights.py).
#
# Smoke (GPUs TRAIN_GPUS, SwanLab project ddvla-ppo-debug, no checkpoints): 2 epochs at lr SMOKE_LR. Pass =
#   both epochs finished; mini-batch 0 of every step has |ratio-1| exactly 0 (rollout fp16 == actor fp16 compute);
#   no non-finite grad norm (skipped optimizer step); grad_norm finite.
# Real run lr: one-update change x = mean |r-1| of step-1 mini-batch 1; true change ~ sqrt(x^2 - floor^2), scaled
#   linearly to TARGET, clamped to [2e-7, 4e-6]; the KL-adaptive lr (target TARGET) keeps correcting it afterwards.
set -u
ROOT=/mnt/workspace/data/jiangxu/ddvla-ppo
cd $ROOT
unset CUDA_VISIBLE_DEVICES
TRAIN_GPUS=${TRAIN_GPUS:-0-3}
EVAL_GPUS=${EVAL_GPUS:-4-5}
SMOKE_LR=${SMOKE_LR:-1.0e-6}
TARGET=${TARGET:-0.08}
EPOCHS=${EPOCHS:-24}
B50=$ROOT/runs/sft/E0-ddvla-libero4-20261103-1435/E0-ddvla-libero4-20261103-1435--50000_chkpt
CFG=libero_spatial_ppo_ddvla
TS=$(date +%m%d-%H%M)
DECISION=logs/fp16_chain_decision-$TS.txt

COMMON=(
    actor.micro_batch_size=16
    actor.model.model_path=$B50
    rollout.model.precision=fp16
    actor.fsdp_config.mixed_precision.param_dtype=fp16
    actor.fsdp_config.mixed_precision.reduce_dtype=fp32
    actor.fsdp_config.mixed_precision.buffer_dtype=fp16
    ++actor.fsdp_config.grad_scaler.enabled=True
    # Default init_scale 65536 overflowed in the first smoke (11-08 18:26: nan, nan at 65536/32768, inf at 16384, ok
    # at 8192); 1024 leaves 8x margin, and growth (every 2000 steps) never happens in a ~100-step run.
    ++actor.fsdp_config.grad_scaler.init_scale=1024
    "env.train.task_weights=[1,1,1,1,5,1,1,1,1,1]"
)

gpus_free() {  # all GPUs in a-b range use < 2 GB
    local a=${1%-*} b=${1#*-}
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
        awk -F', ' -v a=$a -v b=$b '$1>=a && $1<=b && $2>2000 {bad=1} END {exit bad}'
}

say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $DECISION; }

gpus_free $TRAIN_GPUS || { say "ABORT: GPUs $TRAIN_GPUS not free"; exit 1; }

# ---------------- smoke ----------------
KS=$ROOT/runs/diag/kltrace-smoke-fp16-$TS
SMOKE_LOG=logs/smoke_fp16-$TS.log
before=$(ls -d runs/$CFG-* 2>/dev/null | sort | tail -1)
say "smoke start: GPUs $TRAIN_GPUS lr $SMOKE_LR, log $SMOKE_LOG, KL trace $KS"
DDVLA_TRAIN_GPUS=$TRAIN_GPUS DDVLA_KL_TRACE_DIR=$KS bash scripts/launch/launch.sh $CFG \
    runner.max_epochs=2 runner.save_interval=-1 "${COMMON[@]}" \
    actor.optim.lr=$SMOKE_LR actor.optim.adaptive_lr.enabled=False \
    runner.logger.project_name=ddvla-ppo-debug runner.logger.experiment_name=smoke_fp16_taskw_lr$SMOKE_LR \
    > $SMOKE_LOG 2>&1 < /dev/null
rc=$?
SMOKE_DIR=$(ls -d runs/$CFG-* 2>/dev/null | sort | tail -1)
[ "$SMOKE_DIR" != "$before" ] || SMOKE_DIR=""
say "smoke exited rc=$rc dir=$SMOKE_DIR"

RESULT=$(python3 - "$KS" "$SMOKE_DIR/metrics.log" "$SMOKE_LOG" "$TARGET" <<'EOF'
import glob, json, math, re, sys
ks, metrics, log, target = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
fails = []
try:
    text = open(metrics).read()
except OSError:
    text = ""
steps = len(re.findall(r"Global Step:", text))
if steps < 2:
    fails.append(f"only {steps} epochs logged")
gn = re.findall(r"actor/grad_norm=([-0-9.e+naif]+)", text)
if any(not math.isfinite(float(g)) for g in gn):
    fails.append(f"non-finite grad_norm {gn}")
skips = sum(1 for l in open(log, errors="ignore") if "Non-finite grad norm" in l)
if skips:
    fails.append(f"{skips} skipped optimizer steps (non-finite grad norm)")
rows = []
for p in glob.glob(f"{ks}/kl-rank*.jsonl"):
    for l in open(p):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            pass
if not rows:
    fails.append("no KL trace")
else:
    mb0 = [r.get("ratio_abs", 0.0) for r in rows if r["minibatch"] == 0]
    if max(mb0) != 0.0:
        fails.append(f"mini-batch 0 |r-1| max {max(mb0):.3e} != 0")
    first = min(r["global_step"] for r in rows)
    def mean_abs(step, mb):
        v = [r["ratio_abs"] for r in rows if r["global_step"] == step and r["minibatch"] == mb and r.get("ratio_abs", 0) != 0]
        return sum(v) / len(v) if v else float("nan")
    x1, x3 = mean_abs(first, 1), mean_abs(first, 3)
    print(f"INFO step-1 one-update |r-1| {x1:.4f}, after three updates {x3:.4f}")
    if not math.isfinite(x1):
        fails.append("no mini-batch 1 rows")
if fails:
    print("FAIL " + "; ".join(fails))
else:
    floor = 0.04
    true = math.sqrt(max(x1 * x1 - floor * floor, 0.02 ** 2))
    print(f"PASS {true:.5f}")
EOF
)
echo "$RESULT" | tee -a $DECISION
if ! echo "$RESULT" | grep -q "^PASS"; then
    say "smoke FAILED -> real run NOT launched"
    exit 1
fi
TRUE=$(echo "$RESULT" | awk '/^PASS/{print $2}')
LR=$(python3 -c "s=float('$SMOKE_LR'); t=float('$TRUE'); g=float('$TARGET'); lr=min(max(s*g/t,2e-7),4e-6); print(f'{lr:.2e}')")
say "smoke PASSED: true one-update change ~$TRUE at lr $SMOKE_LR -> real run lr $LR (adaptive, target $TARGET)"

# ---------------- real run ----------------
gpus_free $TRAIN_GPUS || { say "ABORT: GPUs $TRAIN_GPUS not free after smoke"; exit 1; }
KR=$ROOT/runs/diag/kltrace-spatial-fp16-$TS
DDVLA_TRAIN_GPUS=$TRAIN_GPUS BASE=$B50 GPUS=$EVAL_GPUS PRECISION=fp16 PPO_LORA_RANK=0 SUITES=spatial EVERY=4 \
DDVLA_KL_TRACE_DIR=$KR bash scripts/launch/train_with_eval.sh $CFG \
    runner.max_epochs=$EPOCHS runner.save_interval=4 "${COMMON[@]}" \
    actor.optim.lr=$LR actor.optim.adaptive_lr.enabled=True actor.optim.adaptive_lr.target=$TARGET \
    actor.optim.adaptive_lr.max_lr=5.0e-6 actor.optim.adaptive_lr.lr_from_config_on_start=True \
    runner.logger.experiment_name=spatial_ddvla_e0-50k_fp16_taskw4x5 | tee -a $DECISION
RD=$(cat logs/latest_run_dir.txt)
echo $RD > logs/spatial_fp16_dir.txt
echo runs/diag/kltrace-spatial-fp16-$TS > logs/spatial_fp16_kltrace.txt
sleep 20
ps -eo pid,args | grep "python -m ddvla_ppo.train_embodied" | grep -v grep | grep -- "log_path=$ROOT/$RD" | awk '{print $1}' | head -1 > logs/spatial_fp16.pid
say "real run launched: dir $RD, python pid $(cat logs/spatial_fp16.pid), eval GPUs $EVAL_GPUS (fp16)"
