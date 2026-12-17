#!/bin/bash
# Influence-aided baseline (Zhang et al., ICCAD 2023), reimplemented in our patched ABC: runs
# testnpn -A 11 single-threaded on a whole input file (one process per mode: ABC's hash cache spans
# functions, so splitting a file changes the time) for the given modes:
#   stock   NPN_INF unset (ABC -A 11 = Zhou et al. 2020)
#   inf     NPN_INF=1 (INF)
#   infp    NPN_INF=2 (INF+, first reading: no S1 anywhere; blows up on a few functions)
#   infpb   NPN_INF=3 (INF+, second reading: S1 dropped from phase selection only)
# Writes data/zhang/<mode>_<K>.log (ABC summary, wall time, machine header) and .times
# (per-function ns and stage times, ABC_NPN_TIMES).  NPN_FAST is NOT set (the baseline is the
# published algorithm, without our butterfly).
#   usage: scripts/baseline_zhang.sh K "mode ..."      e.g. scripts/baseline_zhang.sh 16 "stock infp"
set -u
cd "$(dirname "$0")/.."
K=$1; MODES=$2
ABC=third_party/abc/abc
mkdir -p data/zhang
for m in $MODES; do
  case $m in stock) E="X=1" ;; inf) E="NPN_INF=1" ;; infp) E="NPN_INF=2" ;; infpb) E="NPN_INF=3" ;; *) echo "bad mode $m"; exit 2 ;; esac
  out=data/zhang/${m}_$K
  {
    echo "# mode $m ($E)  file data/epfl_tt_$K.txt  host $(hostname)  start $(date -Iseconds)"
    echo "# cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')  load_before $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "# abc $(git -C third_party/abc log --oneline -1)  + baselines/abc-npn-per-function-timing.patch"
  } > $out.log
  env -u NPN_FAST $E ABC_NPN_TIMES=$out.times /usr/bin/time -f "# wall %e s, maxrss %M KB" $ABC -c "testnpn -A 11 data/epfl_tt_$K.txt" >> $out.log 2>&1
  echo "# end $(date -Iseconds)  load_after $(cut -d' ' -f1-3 /proc/loadavg)" >> $out.log
done
