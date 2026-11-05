#!/bin/bash
# Sample per-GPU used memory every 5 s while a process lives; append "time max_over_gpus per_gpu..." when a new peak
# is seen, and keep a running per-GPU peak in <out>.peak.   usage: gpu_mem_peak.sh <pid> <out>
P=$1; OUT=$2; declare -a PEAK
while kill -0 $P 2>/dev/null; do
  mapfile -t M < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  new=0
  for i in "${!M[@]}"; do [ "${M[$i]}" -gt "${PEAK[$i]:-0}" ] && { PEAK[$i]=${M[$i]}; new=1; }; done
  [ $new = 1 ] && echo "$(date +%H:%M:%S) ${PEAK[*]}" >> $OUT
  echo "${PEAK[*]}" > $OUT.peak
  sleep 5
done
