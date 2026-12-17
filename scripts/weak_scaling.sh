#!/bin/bash
# Weak scaling: p threads canonicalise p * W random functions (NPN_SAMPLE=count,seed; seed = rep, so
# CPU and GPU runs of one rep see the same subset).  W = 4000 for the 16-input set and 180 for the
# 3,000-function 18/20-input samples (16 threads use 2,880).  One job at a time.
# Output: "impl dataset threads rep wall_s functions", after a machine header; summarise with
#   python3 analysis/summ_sweep.py --weak OUT.txt
#   usage: scripts/weak_scaling.sh OUT.txt [REPS] [THREADS...]
set -u
cd "$(dirname "$0")/.."
OUT=$1
REPS=${2:-3}
shift 2 2>/dev/null
THREADS=${*:-1 2 4 8 16}
DATA=${DATA:-"data/epfl_tt_16.txt:4000 data/big/sample_18.bin:180 data/big/sample_20.bin:180"}  # file:W
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NVCC=${NVCC:-$(command -v nvcc)}

{
  echo "# weak scaling, functions per thread: $DATA"
  echo "# host $(hostname)  date $(date -Iseconds)"
  echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  logical_cpus $(nproc)"
  echo "# gpu $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "# nvcc $($NVCC --version | tail -1)"
  echo "# g++ $(${CXX:-g++} --version | head -1)"
  echo "# load_before $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# impl dataset threads rep wall_s functions"
} > "$OUT"

for rep in $(seq 1 "$REPS"); do
  for d in $DATA; do
    f=${d%:*}; W=${d#*:}
    b=$(basename "$f"); b=${b%.*}
    for t in $THREADS; do
      cnt=$((t * W))
      for impl in npn_canon npn_canon_gpu; do
        w=$(OMP_NUM_THREADS=$t NPN_SAMPLE=$cnt,$rep ./$impl "$f" | grep -o 'wall=[0-9.]*' | cut -d= -f2)
        echo "$impl $b $t $rep $w $cnt" | tee -a "$OUT"
      done
    done
  done
done
echo "# load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
