#!/bin/bash
# Throughput curve: fixed thread count (default 16), growing number of random functions
# (NPN_SAMPLE=count,seed; seed = rep, CPU and GPU see the same subset).  One job at a time.
# Output: "impl dataset functions rep wall_s" after a machine header; summarise with analysis/summ_tput.py.
#   usage: THREADS=16 scripts/throughput.sh OUT.txt [REPS]
set -u
cd "$(dirname "$0")/.."
OUT=$1
REPS=${2:-3}
T=${THREADS:-16}
declare -A COUNTS=(
  [data/epfl_tt_16.txt]="1000 2000 4000 8000 16000 32000 64000"
  [data/big/sample_18.bin]="100 200 500 1000 2000 3000"
  [data/big/sample_20.bin]="100 200 500 1000 2000 3000"
  [data/big/all_18.bin]="100 1000 4000 16000 64000"
  [data/big/all_20.bin]="100 1000 4000 16000 64000"
)
FILES=${DATA:-"data/epfl_tt_16.txt data/big/sample_18.bin data/big/sample_20.bin"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NVCC=${NVCC:-$(command -v nvcc)}
{
  echo "# throughput, threads=$T"
  echo "# host $(hostname)  date $(date -Iseconds)"
  echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  logical_cpus $(nproc)"
  echo "# gpu $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "# nvcc $($NVCC --version | tail -1)"
  echo "# g++ $(${CXX:-g++} --version | head -1)"
  echo "# load_before $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# impl dataset functions rep wall_s"
} > "$OUT"
for rep in $(seq 1 "$REPS"); do
  for f in $FILES; do
    b=$(basename "$f"); b=${b%.*}
    for c in ${COUNTS[$f]}; do
      for impl in npn_canon npn_canon_gpu; do
        w=$(OMP_NUM_THREADS=$T NPN_SAMPLE=$c,$rep ./$impl "$f" | grep -o 'wall=[0-9.]*' | cut -d= -f2)
        echo "$impl $b $c $rep $w" | tee -a "$OUT"
      done
    done
  done
done
echo "# load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
