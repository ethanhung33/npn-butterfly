#!/bin/bash
# small_sizes.sh OUT.txt [REPS] [K...]: all unique EPFL cut functions with K inputs (default 6 8 10 12
# 14 16): ours on 1 and 16 threads, Lazy Man's semi-canonical form (--semi, single-threaded) and
# ABC testnpn -A 11 (stock, single-threaded; skipped for K=16, which takes ~20 min per run).
# One job at a time. Output lines: "impl K threads rep wall_s classes". Summarise with summ_small.py.
set -u
cd "$(dirname "$0")/.."
OUT=$1; REPS=${2:-3}; shift 2 2>/dev/null
KS=${*:-6 8 10 12 14 16}
ABC=third_party/abc/abc
{
  echo "# host $(hostname)  date $(date -Iseconds)"
  echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  logical_cpus $(nproc)"
  echo "# g++ $(${CXX:-g++} --version | head -1)"
  echo "# load_before $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# impl K threads rep wall_s classes"
} > "$OUT"
for rep in $(seq 1 "$REPS"); do
  for K in $KS; do
    f=data/epfl_tt_$K.txt
    for t in 1 16; do
      l=$(OMP_NUM_THREADS=$t ./npn_canon "$f" | grep '^exact')
      echo "ours $K $t $rep $(grep -o 'wall=[0-9.]*' <<< "$l" | cut -d= -f2) $(grep -o 'classes=[0-9]*' <<< "$l" | cut -d= -f2)" | tee -a "$OUT"
    done
    [ -n "${OURS_ONLY:-}" ] && { echo "# load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"; continue; }
    l=$(OMP_NUM_THREADS=1 ./npn_canon --semi "$f" | grep '^semi')
    echo "semi $K 1 $rep $(grep -o 'total=[0-9.]*' <<< "$l" | cut -d= -f2) $(grep -o 'classes=[0-9]*' <<< "$l" | cut -d= -f2)" | tee -a "$OUT"
    if [ "$K" -lt 16 ]; then
      l=$(env -u NPN_FAST -u NPN_FORCE_CA -u NPN_INF $ABC -c "testnpn -A 11 $f" | grep Classes)
      echo "abc $K 1 $rep $(sed -E 's/.*Time = *([0-9.]+).*/\1/' <<< "$l") $(sed -E 's/.*Classes = *([0-9]+).*/\1/' <<< "$l")" | tee -a "$OUT"
    fi
    echo "# load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
  done
done
echo "# load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
