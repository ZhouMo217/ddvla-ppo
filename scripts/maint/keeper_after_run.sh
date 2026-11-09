#!/usr/bin/env bash
# Wait for a training process to exit, then hand its GPUs back to the user's GPU keeper
# (/mnt/workspace/gpu_keep.py, same command the user runs by hand).
# Usage: nohup setsid bash scripts/maint/keeper_after_run.sh <train_pid> <gpu_csv e.g. 4,5,6,7> > log 2>&1 &
set -u
PID=$1
GPUS=$2
echo "$(date '+%F %T') waiting for pid $PID to exit; then keeper on GPUs $GPUS"
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') pid $PID exited; waiting for GPUs $GPUS to drain (max 10 min)"
for i in $(seq 1 60); do
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | awk -F', ' '$2>2000' | wc -l)
  [ "$busy" -eq 0 ] && break
  sleep 10
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i "$GPUS"
cd /mnt/workspace && CUDA_VISIBLE_DEVICES=$GPUS nohup setsid deepspeed --master_port 29511 gpu_keep.py >> /mnt/workspace/log.txt 2>&1 < /dev/null &
echo "$(date '+%F %T') keeper started on GPUs $GPUS (launcher pid $!)"
