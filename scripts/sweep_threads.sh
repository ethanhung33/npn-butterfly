#!/bin/bash
# Thread sweep: npn_canon (CPU) and npn_canon_gpu (GPU + host threads), 1..16 threads, REPS runs each,
# one job at a time.  Output: one line per run, "impl dataset threads rep wall_s", after a header
# describing the machine.  Summarise with analysis/summ_sweep.py.
#   usage: scripts/sweep_threads.sh OUT.txt [REPS] [THREADS...]
# DATA="f1 f2 ..." overrides the inputs; SINGLE_REPS=k runs the single-thread CPU case only in the
# first k reps (long runs; earlier 3-rep spreads were < 4%).
# GPU index: CUDA_VISIBLE_DEVICES (default 0).  Stop with Ctrl-C; partial output is kept.
set -u
cd "$(dirname "$0")/.."
OUT=$1
REPS=${2:-3}
shift 2 2>/dev/null
THREADS=${*:-1 2 4 8 16}
DATA=${DATA:-"data/epfl_tt_16.txt data/big/sample_18.bin data/big/sample_20.bin"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NVCC=${NVCC:-$(command -v nvcc)}
SINGLE_REPS=${SINGLE_REPS:-$REPS}

{
  echo "# host $(hostname)  date $(date -Iseconds)"
  echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  logical_cpus $(nproc)"
  echo "# gpu $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "# nvcc $($NVCC --version | tail -1)"
  echo "# g++ $(${CXX:-g++} --version | head -1)"
  echo "# load_before $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# impl dataset threads rep wall_s"
} > "$OUT"

for rep in $(seq 1 "$REPS"); do
  for f in $DATA; do
    b=$(basename "$f"); b=${b%.*}
    for t in $THREADS; do
      for impl in npn_canon npn_canon_gpu; do
        [ "$impl" = npn_canon ] && [ "$t" = 1 ] && [ "$rep" -gt "$SINGLE_REPS" ] && continue
        w=$(OMP_NUM_THREADS=$t ./$impl "$f" | grep -o 'wall=[0-9.]*' | cut -d= -f2)
        echo "$impl $b $t $rep $w" | tee -a "$OUT"
      done
    done
  done
done
echo "# load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
