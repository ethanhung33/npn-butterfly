# analysis/reorder.py IN.bin PROF.txt OUT.bin KEY  -- KEY: enum (col 9) or cand (col 1); heaviest first
import sys, struct, mmap
inp, prof, out, key = sys.argv[1:5]
col = {"enum": 9, "cand": 1}[key]
w = [float(l.split()[col]) for l in open(prof) if not l.startswith('#')]
order = sorted(range(len(w)), key=lambda i: (-w[i], i))
with open(inp, 'rb') as f:
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    n, cnt = struct.unpack('<ii', m[:8])
    assert cnt == len(w), (cnt, len(w))
    sz = 8 * max(1, (1 << n) // 64)
    with open(out, 'wb') as g:
        g.write(m[:8])
        for i in order: g.write(m[8 + i*sz: 8 + (i+1)*sz])
with open(out + '.order', 'w') as g: g.write('\n'.join(map(str, order)) + '\n')
print(out, n, cnt)
