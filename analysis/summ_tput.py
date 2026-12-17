#!/usr/bin/env python3
"""Summarise throughput.sh output: median wall per (dataset, functions), functions per second for
CPU and GPU, and the GPU/CPU ratio.

usage: analysis/summ_tput.py TPUT.txt
"""
import statistics
import sys
from collections import defaultdict

runs = defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        print(line.rstrip())
        continue
    impl, ds, c, rep, w = line.split()
    runs[(impl, ds, int(c))].append(float(w))
med = {k: statistics.median(v) for k, v in runs.items()}
for ds in sorted({k[1] for k in med}):
    print(f"\n{ds}")
    print("functions  cpu_s   cpu_f/s    gpu_s   gpu_f/s    gpu/cpu")
    for c in sorted({k[2] for k in med if k[1] == ds}):
        cs, gs = med[("npn_canon", ds, c)], med[("npn_canon_gpu", ds, c)]
        print(f"{c:9d}  {cs:6.3f}  {c / cs:8.0f}  {gs:6.3f}  {c / gs:8.0f}  {cs / gs:6.1f}x")
