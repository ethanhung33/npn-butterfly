#!/bin/bash
# Regenerate the benchmark inputs (not in the repository: about 13 GB in total).
#   data/epfl_tt_<K>.txt  all unique K-input cut functions of the 20 EPFL circuits, K = 6..16 (even),
#                         one hex truth table per line (MSB first, as ABC testnpn)
#   data/big/all_<K>.bin  all unique 18- and 20-input cut functions (binary, gen_big format)
#   data/big/sample_<K>.bin  fixed 3,000-function samples (seed 12345) used by some scripts' defaults
# usage: ./gen_data.sh [small|big|all]      (default: small = 6..16 inputs, about 1 GB)
# Needs: make (gen_tt, gen_big) and ./setup_third_party.sh.
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-small}
B=third_party/GNN-NPN/third-party/benchmarks
AIGS=$(ls $B/arithmetic/*.aig $B/random_control/*.aig)
mkdir -p data/big

if [ "$WHAT" = small ] || [ "$WHAT" = all ]; then
  for K in 6 8 10 12 14 16; do
    [ -s data/epfl_tt_$K.txt ] || ./gen_tt $K data/epfl_tt_$K.txt $AIGS
  done
  wc -l data/epfl_tt_*.txt
fi

if [ "$WHAT" = big ] || [ "$WHAT" = all ]; then
  for K in 18 20; do
    [ -s data/big/all_$K.bin ]    || ./gen_big $K 1000000 data/big/all_$K.bin $AIGS 2> data/big/gen_all_$K.log
    [ -s data/big/sample_$K.bin ] || ./gen_big $K 3000 data/big/sample_$K.bin $AIGS 2> data/big/gen_sample_$K.log
  done
  ls -la data/big/*.bin
fi
