#!/bin/bash
# partition_runs.sh OUT_LOG [K...]: for each input count K (default 6 8 10 12 14 16), dump ABC's
# canonical forms per function (stock testnpn -A 11 with ABC_NPN_CANON, single-threaded) and ours (npn_canon NPN_HASH_OUT,
# 16 threads), then check that both induce the same partition (analysis/partition_check.py).
# Outputs go to data/partition/; one job at a time (shared machine).
set -u
cd "$(dirname "$0")/.."
OUT=$1; shift
KS=${*:-6 8 10 12 14 16}
ABC=third_party/abc/abc
mkdir -p data/partition
{
  echo "# partition_runs.sh $(date -Is) host=$(hostname -s) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "# ABC: testnpn -A 11, ABC_NPN_CANON (stock, NPN_FAST unset); ours: npn_canon, OMP_NUM_THREADS=16"
} > "$OUT"
for K in $KS; do
  echo "## K=$K load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT"
  env -u NPN_FAST -u NPN_FORCE_CA -u NPN_INF ABC_NPN_CANON=data/partition/abc_$K.canon \
    /usr/bin/time -f "# abc wall %e s" $ABC -c "testnpn -A 11 data/epfl_tt_$K.txt" >> "$OUT" 2>&1
  OMP_NUM_THREADS=16 NPN_HASH_OUT=data/partition/ours_$K.hash ./npn_canon data/epfl_tt_$K.txt >> "$OUT" 2>&1
  python3 analysis/partition_check.py data/partition/abc_$K.canon data/partition/ours_$K.hash >> "$OUT" 2>&1
done
echo "# done $(date -Is)" >> "$OUT"
