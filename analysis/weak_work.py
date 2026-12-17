#!/usr/bin/env python3
"""Check weak-scaling runs against the work each random subset actually contains.

Re-creates NPN_SAMPLE (std::mt19937_64 + partial Fisher-Yates, as in npn_canon.cpp) and sums the
single-thread per-function times of npn_canon_prof (data/prof/<dataset>.txt) over each subset.
ideal = work / threads; ratio = measured CPU wall / ideal (1.0 = no parallel overhead).

usage: analysis/weak_work.py WEAK.txt
"""
import statistics
import sys
from collections import defaultdict


class MT19937_64:
    def __init__(self, seed):
        self.mt = [0] * 312
        self.mt[0] = seed & 0xFFFFFFFFFFFFFFFF
        for i in range(1, 312):
            self.mt[i] = (6364136223846793005 * (self.mt[i - 1] ^ (self.mt[i - 1] >> 62)) + i) & 0xFFFFFFFFFFFFFFFF
        self.i = 312

    def __call__(self):
        if self.i >= 312:
            for k in range(312):
                y = (self.mt[k] & 0xFFFFFFFF80000000) | (self.mt[(k + 1) % 312] & 0x7FFFFFFF)
                v = self.mt[(k + 156) % 312] ^ (y >> 1)
                if y & 1:
                    v ^= 0xB5026F5AA96619E9
                self.mt[k] = v
            self.i = 0
        x = self.mt[self.i]
        self.i += 1
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000
        x ^= (x << 37) & 0xFFF7EEE000000000
        x ^= x >> 43
        return x & 0xFFFFFFFFFFFFFFFF


def sample(total, cnt, seed):
    idx = list(range(total))
    rng = MT19937_64(seed)
    for i in range(cnt):
        j = i + rng() % (total - i)
        idx[i], idx[j] = idx[j], idx[i]
    return idx[:cnt]


times = {}
runs = defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    impl, ds, t, rep, wall, cnt = line.split()
    if impl != "npn_canon":
        continue
    if ds not in times:
        times[ds] = [float(l.split()[2]) for l in open(f"data/prof/{ds}.txt") if not l.startswith("#")]
    T = times[ds]
    work = sum(T[i] for i in sample(len(T), int(cnt), int(rep)))
    ideal = work / int(t)
    runs[(ds, int(t))].append((float(wall), ideal, float(wall) / ideal))

for ds in sorted({k[0] for k in runs}):
    print(f"\n{ds}: per rep (wall / ideal), ideal = single-thread work of the subset / threads")
    for t in sorted(k[1] for k in runs if k[0] == ds):
        r = runs[(ds, t)]
        cells = "  ".join(f"{w:.3f}/{i:.3f}={q:.2f}" for w, i, q in r)
        print(f"  t={t:2d}  {cells}   median ratio {statistics.median(q for _, _, q in r):.2f}")
