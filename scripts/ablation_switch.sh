#!/bin/bash
# Ablation with the switches of the current build (no git history needed).  One job at a time.
# Output: "label impl dataset threads rep wall_s hash" (hash vs data/gpu/<dataset>.cpu.hash) after a
# machine header; summarise with analysis/summ_ablation.py.
#   usage: scripts/ablation_switch.sh OUT.txt [REPS]
# Leave-one-out (full system minus one optimisation):
#   full            all optimisations
#   -alloc          NPN_ABL_ALLOC: original per-function table construction (no reuse)
#   -u32            NPN_TABLE64: int64 tables
#   -bfly           NPN_ABL_BFLY: bit-by-bit load, full-table pass per butterfly level
#   -lf             NPN_ABL_LF: recompute log2(d!) for every phase key
#   -sym            NPN_ABL_SYM: copy-based symmetry tests
#   -enum           NPN_ABL_ENUM: candidate enumeration inside one thread
#   -taskcap        NPN_ABL_TASKCAP: no per-thread task cap
#   -prune          NPN_ABL_PRUNE: no pruning of repeated tied phases (orbit test)
#   -dyn            NPN_SCHED=static (CPU only)
#   -batch          NPN_GPU_BATCH=1 (GPU only, overlap kept)
#   -overlap        NPN_GPU_OVERLAP=0 (GPU only)
#   none            every CPU switch off (about the original version)
# GPU cumulative (step0 -> step5 adds one optimisation each):
#   step0 batch 1, no overlap, sequential enumeration, copy-based symmetry; step1 +batches;
#   step2 +overlap; step3 +parallel enumeration; step4 +word-level symmetry; step5 +tied-phase pruning (= full)
set -u
cd "$(dirname "$0")/.."
OUT=$1
REPS=${2:-3}
DATA=${DATA:-"data/epfl_tt_16.txt data/big/sample_18.bin data/big/sample_20.bin"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NVCC=${NVCC:-$(command -v nvcc)}
HASH=$(mktemp)
trap 'rm -f "$HASH"' EXIT
{
  echo "# ablation with switches"
  echo "# host $(hostname)  date $(date -Iseconds)"
  echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  logical_cpus $(nproc)"
  echo "# gpu $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "# nvcc $($NVCC --version | tail -1)"
  echo "# g++ $(${CXX:-g++} --version | head -1)"
  echo "# load_before $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# label impl dataset threads rep wall_s hash"
} > "$OUT"

run() {  # label binary threads dataset rep [env...]
  local label=$1 bin=$2 t=$3 f=$4 rep=$5; shift 5
  local b=$(basename "$f"); b=${b%.*}
  rm -f "$HASH"
  local w=$(env OMP_NUM_THREADS=$t NPN_HASH_OUT="$HASH" "$@" "$bin" "$f" | grep -o 'wall=[0-9.]*' | cut -d= -f2)
  local h=n/a
  if [ -s "$HASH" ]; then cmp -s "$HASH" "data/gpu/$b.cpu.hash" && h=match || h=MISMATCH; fi
  echo "$label $(basename "$bin") $b $t $rep $w $h" | tee -a "$OUT"
}

CPU_LOO=(
  "full|"
  "-alloc|NPN_ABL_ALLOC=1"
  "-u32|NPN_TABLE64=1"
  "-bfly|NPN_ABL_BFLY=1"
  "-lf|NPN_ABL_LF=1"
  "-sym|NPN_ABL_SYM=1"
  "-enum|NPN_ABL_ENUM=1"
  "-taskcap|NPN_ABL_TASKCAP=1"
  "-prune|NPN_ABL_PRUNE=1"
  "none|NPN_ABL_ALLOC=1 NPN_TABLE64=1 NPN_ABL_BFLY=1 NPN_ABL_LF=1 NPN_ABL_SYM=1 NPN_ABL_ENUM=1 NPN_ABL_TASKCAP=1 NPN_ABL_PRUNE=1"
)
GPU_LOO=(
  "full|"
  "-batch|NPN_GPU_BATCH=1"
  "-overlap|NPN_GPU_OVERLAP=0"
  "-enum|NPN_ABL_ENUM=1"
  "-sym|NPN_ABL_SYM=1"
  "-taskcap|NPN_ABL_TASKCAP=1"
  "-prune|NPN_ABL_PRUNE=1"
)
GPU_CUM=(
  "step0|NPN_GPU_BATCH=1 NPN_GPU_OVERLAP=0 NPN_ABL_ENUM=1 NPN_ABL_SYM=1 NPN_ABL_PRUNE=1"
  "step1|NPN_GPU_OVERLAP=0 NPN_ABL_ENUM=1 NPN_ABL_SYM=1 NPN_ABL_PRUNE=1"
  "step2|NPN_ABL_ENUM=1 NPN_ABL_SYM=1 NPN_ABL_PRUNE=1"
  "step3|NPN_ABL_SYM=1 NPN_ABL_PRUNE=1"
  "step4|NPN_ABL_PRUNE=1"
  "step5|"
)
for rep in $(seq 1 "$REPS"); do
  for f in $DATA; do
    for t in ${ABL_THREADS:-1 16}; do
      for c in "${CPU_LOO[@]}"; do run "${c%%|*}" ./npn_canon $t "$f" "$rep" ${c#*|}; done
    done
    run -dyn ./npn_canon 16 "$f" "$rep" NPN_SCHED=static
    for c in "${GPU_LOO[@]}" "${GPU_CUM[@]}"; do run "${c%%|*}" ./npn_canon_gpu 16 "$f" "$rep" ${c#*|}; done
  done
done
echo "# load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
