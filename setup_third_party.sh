#!/bin/bash
# Fetch the third-party code at the commits used in the paper:
#   third_party/abc      ABC (berkeley-abc/abc @ 95fa450) + baselines/abc-npn-per-function-timing.patch, built
#   third_party/GNN-NPN  GNN-NPN (UCLA-VAST/GNN-NPN @ a5afdca, unmodified): mockturtle and kitty
#                        headers and the EPFL benchmark AIGs
# usage: [JOBS=N] ./setup_third_party.sh      (ABC is needed only for the baselines)
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-8}
mkdir -p third_party

if [ ! -d third_party/GNN-NPN ]; then
  git clone https://github.com/UCLA-VAST/GNN-NPN.git third_party/GNN-NPN
  git -C third_party/GNN-NPN checkout -q a5afdca
fi

if [ ! -d third_party/abc ]; then
  git clone https://github.com/berkeley-abc/abc.git third_party/abc
  git -C third_party/abc checkout -q 95fa450
  git -C third_party/abc apply "$PWD/baselines/abc-npn-per-function-timing.patch"
fi
if [ ! -x third_party/abc/abc ]; then
  make -C third_party/abc ABC_USE_NO_READLINE=1 -j"$JOBS"
fi

echo "third_party ready: GNN-NPN @ $(git -C third_party/GNN-NPN rev-parse --short HEAD), abc @ $(git -C third_party/abc rev-parse --short HEAD) (patched)"
