#!/bin/bash
# rerun_pruning.sh: every timing for the paper with the tied-phase pruning build (2026-11-21), one job
# at a time, 16 threads at most, GPU 0. 18/20 inputs use the full unique sets (data/big/all_*.bin;
# regenerate with gen_big K 1000000 ... if missing). About 2 hours on an idle eda41.
# Choices (agreed 2026-11-21): ablation at 16 threads only; the single-thread CPU strong-scaling run
# once (3-rep spreads were < 4%); ABC and semi-canonical rows of the 6-16-input table are reused from
# data/sweep/eda41_small_sizes_prepruning.txt (those programs did not change).
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
D=data/sweep
FULL="data/epfl_tt_16.txt data/big/all_18.bin data/big/all_20.bin"
log() { echo "[$(date +%H:%M:%S)] $*"; }

log strong;     DATA="$FULL" SINGLE_REPS=1 scripts/sweep_threads.sh $D/eda41_rtx5090_v2.txt 3 1 2 4 8 16 > /dev/null
log ablation;   DATA="$FULL" ABL_THREADS=16 scripts/ablation_switch.sh $D/eda41_rtx5090_v2_ablation.txt 3 > /dev/null
log weak;       DATA="data/epfl_tt_16.txt:4000 data/big/all_18.bin:4000 data/big/all_20.bin:4000" \
                  scripts/weak_scaling.sh $D/eda41_rtx5090_v2_weak.txt 3 1 2 4 8 16 > /dev/null
log throughput; DATA="$FULL" THREADS=16 scripts/throughput.sh $D/eda41_rtx5090_v2_tput.txt 3 > /dev/null
log profile
mkdir -p data/prof/v2
for f in $FULL; do
  b=$(basename "${f%.*}")
  OMP_NUM_THREADS=1 NPN_PROF_OUT=data/prof/v2/$b.txt ./npn_canon_prof "$f" > data/prof/v2/$b.log 2>&1
done
log small;      OURS_ONLY=1 scripts/small_sizes.sh $D/eda41_small_sizes_v2.txt 3 > /dev/null
log done
