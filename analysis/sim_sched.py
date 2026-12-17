# analysis/sim_sched.py LABEL FILE COL SCALE [FILE...]: greedy dynamic list scheduling in file order
import sys, heapq
label, col, scale, files = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
ts = [float(l.split()[col]) * scale for f in files for l in open(f) if l.strip()]
tot, mx = sum(ts), max(ts)
print(f"{label}: functions={len(ts)} total={tot:.1f}s max={mx:.3f}s")
for p in [1, 2, 4, 8, 16, 32, 64, 128]:
    h = [0.0] * p
    for t in ts:
        heapq.heapreplace(h, h[0] + t)
    w = max(h)
    print(f"  p={p:3d} wall={w:9.2f}s speedup={tot / w:7.2f}x  (bound max(total/p,max)={max(tot / p, mx):.2f}s)")
