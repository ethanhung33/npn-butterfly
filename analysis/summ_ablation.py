#!/usr/bin/env python3
"""Summarise ablation_run.sh output: median wall per (label, impl, dataset, threads) and hash status.

usage: analysis/summ_ablation.py ABL.txt
"""
import statistics
import sys
from collections import defaultdict

runs, hashes = defaultdict(list), defaultdict(set)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        print(line.rstrip())
        continue
    label, impl, ds, t, rep, w, h = line.split()
    runs[(impl, label, ds, int(t))].append(float(w))
    hashes[(impl, label, ds, int(t))].add(h)
dss = sorted({k[2] for k in runs})
print("\nimpl           label       threads  " + "  ".join(f"{d:>14s}" for d in dss) + "  hash")
for key in sorted({(k[0], k[1], k[3]) for k in runs}):
    impl, label, t = key
    cells = []
    hs = set()
    for d in dss:
        v = runs.get((impl, label, d, t))
        cells.append(f"{statistics.median(v):14.3f}" if v else f"{'-':>14s}")
        hs |= hashes.get((impl, label, d, t), set())
    print(f"{impl:14s} {label:10s} {t:8d}  " + "  ".join(cells) + "  " + ",".join(sorted(hs)))
