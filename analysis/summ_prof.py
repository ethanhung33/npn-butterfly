#!/usr/bin/env python3
"""Summarise npn_canon_prof per-function stage times (NPN_PROF_OUT files).

usage: analysis/summ_prof.py data/prof/<name>.txt ...
For each file: stage shares over all functions, over the slowest 10% and 1%, and how many
functions each stage dominates.
"""
import sys

STAGES = ["cofactor", "symmetry", "alloc", "load", "butterfly", "phase", "enum"]


def shares(rows):
    tot = [sum(r[3 + k] for r in rows) for k in range(len(STAGES))]
    s = sum(tot) or 1.0
    return " ".join(f"{n}={100 * t / s:5.1f}%" for n, t in zip(STAGES, tot))


for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        if line.startswith("#"):
            continue
        p = line.split()
        rows.append([int(p[0]), int(p[1])] + [float(x) for x in p[2:]])
    rows.sort(key=lambda r: r[2])
    n = len(rows)
    times = [r[2] for r in rows]
    print(f"== {path}: {n} functions, total {sum(times):.2f}s, median {times[n // 2] * 1e3:.2f}ms, "
          f"p99 {times[int(n * 0.99)] * 1e3:.2f}ms, max {times[-1] * 1e3:.2f}ms")
    print(f"  all        {shares(rows)}")
    print(f"  slowest10% {shares(rows[int(n * 0.9):])}")
    print(f"  slowest1%  {shares(rows[int(n * 0.99):])}")
    dom = [0] * len(STAGES)
    for r in rows:
        dom[max(range(len(STAGES)), key=lambda k: r[3 + k])] += 1
    print("  dominant stage count: " + " ".join(f"{s}={c}" for s, c in zip(STAGES, dom)))
