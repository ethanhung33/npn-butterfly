#!/usr/bin/env python3
"""Summarise sweep_threads.sh output: median wall time per (dataset, threads) for CPU and GPU,
CPU speedup over 1 thread, and GPU speedup over CPU at the same thread count and over CPU 16 threads.
With --weak (weak_scaling.sh output): functions per run and weak-scaling efficiency T(1) / T(p).

usage: analysis/summ_sweep.py [--weak] SWEEP.txt
"""
import statistics
import sys
from collections import defaultdict

weak = sys.argv[1] == "--weak"
runs = defaultdict(list)
nfun = {}
for line in open(sys.argv[-1]):
    if line.startswith("#"):
        print(line.rstrip())
        continue
    p = line.split()
    if len(p) >= 5 and p[4]:
        runs[(p[0], p[1], int(p[2]))].append(float(p[4]))
        if len(p) == 6:
            nfun[(p[1], int(p[2]))] = int(p[5])

med = {k: statistics.median(v) for k, v in runs.items()}
for ds in sorted({k[1] for k in med}):
    ts = sorted({k[2] for k in med if k[1] == ds})
    cpu1 = med.get(("npn_canon", ds, 1))
    cpuMax = med.get(("npn_canon", ds, max(ts)))
    print(f"\n{ds}  (median of {len(runs[('npn_canon', ds, ts[0])])} runs)")
    if weak:
        g1 = med.get(("npn_canon_gpu", ds, 1))
        print("threads  functions  cpu_s   cpu_eff  gpu_s   gpu_eff  gpu/cpu_same_t")
        for t in ts:
            c = med.get(("npn_canon", ds, t))
            g = med.get(("npn_canon_gpu", ds, t))
            print(f"{t:7d}  {nfun.get((ds, t), 0):9d}  {c:6.3f}  {cpu1 / c:6.2f}  {g:6.3f}  {g1 / g:6.2f}  {c / g:13.1f}x")
        continue
    print("threads  cpu_s   cpu_speedup  gpu_s   gpu/cpu_same_t  gpu/cpu_max_t")
    for t in ts:
        c = med.get(("npn_canon", ds, t))
        g = med.get(("npn_canon_gpu", ds, t))
        print(f"{t:7d}  {c:6.3f}  {cpu1 / c:10.1f}x  {g:6.3f}  {c / g:13.1f}x  {cpuMax / g:12.1f}x")
