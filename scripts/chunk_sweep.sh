#!/bin/bash
# Chunk-size sweep of the CPU dynamic schedule (NPN_CHUNK), plus static for reference.
# Output: one line per run, "dataset threads chunk rep wall_s", after a machine header.
#   usage: scripts/chunk_sweep.sh OUT.txt [REPS] [DATA]
# THREADS="16 64" and CHUNKS="1 4 16 64 256 1024" override the defaults.
set -u
cd "$(dirname "$0")/.."
OUT=$1
REPS=${2:-3}
DATA=${3:-data/epfl_tt_16.txt}
THREADS=${THREADS:-"16 64"}
CHUNKS=${CHUNKS:-"1 4 16 64 256 1024"}
b=$(basename "$DATA"); b=${b%.*}

{
  echo "# host $(hostname)  date $(date -Iseconds)"
  echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  logical_cpus $(nproc)"
  echo "# g++ $(${CXX:-g++} --version | head -1)"
  echo "# load_before $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# dataset threads chunk rep wall_s"
} > "$OUT"

for rep in $(seq 1 "$REPS"); do
  for t in $THREADS; do
    for c in $CHUNKS static; do
      if [ "$c" = static ]; then
        w=$(OMP_NUM_THREADS=$t NPN_SCHED=static ./npn_canon "$DATA" | grep -o 'wall=[0-9.]*' | cut -d= -f2)
      else
        w=$(OMP_NUM_THREADS=$t NPN_CHUNK=$c ./npn_canon "$DATA" | grep -o 'wall=[0-9.]*' | cut -d= -f2)
      fi
      echo "$b $t $c $rep $w" | tee -a "$OUT"
    done
  done
done
echo "# load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
