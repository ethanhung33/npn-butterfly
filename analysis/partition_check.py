# analysis/partition_check.py A B: A and B list one class label per function (same function order, one
# per line; any token, e.g. ABC canonical truth table or our canonical-form hash; with several
# files per side, join them with commas in file order). Checks that the two labelings induce the
# same partition, i.e. label_A <-> label_B is a bijection. Stronger than equal class counts.
import sys

def read(spec):
    out = []
    for f in spec.split(","):
        out += [l.split()[0] for l in open(f) if l.strip()]
    return out

a, b = read(sys.argv[1]), read(sys.argv[2])
if len(a) != len(b):
    sys.exit(f"length mismatch: {len(a)} vs {len(b)}")
ab, ba, bad = {}, {}, 0
for i, (x, y) in enumerate(zip(a, b)):
    if ab.setdefault(x, y) != y or ba.setdefault(y, x) != x:
        bad += 1
        if bad <= 5:
            print(f"conflict at function {i}: {x[:16]} / {y[:16]}")
print(f"functions={len(a)} classes A={len(ab)} B={len(ba)} conflicts={bad} "
      f"{'SAME PARTITION' if bad == 0 else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
