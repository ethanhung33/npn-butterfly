# analysis/npn_coverage.py COUNTS HASHES: COUNTS has, per unique function, the number of cuts with that
# function (gen_big with GEN_BIG_COUNTS); HASHES has the exact NPN canonical-form hash of the same
# functions in the same order (npn_canon with NPN_HASH_OUT). Prints the exact class count and how
# many classes cover 50/75/90% of all cuts (greedy by class size, as classes_for_coverage in
# gen_classes.cpp), next to the number of unique functions needed.
import sys
from collections import Counter

counts = [int(l) for l in open(sys.argv[1]) if l.strip()]
hashes = [l.split()[0] for l in open(sys.argv[2]) if l.strip()]
if len(counts) != len(hashes):
    sys.exit(f"length mismatch: {len(counts)} vs {len(hashes)}")
total = sum(counts)
by_class = Counter()
for c, h in zip(counts, hashes):
    by_class[h] += c

def cover(sizes, frac):
    need, acc = 0, 0
    for s in sorted(sizes, reverse=True):
        if acc >= frac * total:
            break
        acc += s
        need += 1
    return need

print(f"cuts={total} unique={len(counts)} npn_exact={len(by_class)}")
for fr in (0.5, 0.75, 0.9):
    print(f"cover{fr * 100:.0f}%: unique={cover(counts, fr)} exact_classes={cover(by_class.values(), fr)}")
