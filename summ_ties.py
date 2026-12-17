import sys
for p in sys.argv[1:]:
    rows=[l.split() for l in open(p) if not l.startswith('#')]
    n=int(rows[0][0]); m=sorted(int(r[1]) for r in rows); c=sorted(float(r[4]) for r in rows)
    sec=sorted(float(r[7]) for r in rows); N=len(rows)
    q=lambda a,f:a[min(N-1,int(f*N))]
    print(f"K={n} N={N} classes m: med={q(m,.5)} p99={q(m,.99)} max={m[-1]} | cand: med={q(c,.5):.0f} p99={q(c,.99):.0f} p99.9={q(c,.999):.0f} max={c[-1]:.0f} "
          f"| >100: {sum(x>100 for x in c)} >1e4: {sum(x>1e4 for x in c)} >1e6: {sum(x>1e6 for x in c)} | est sec: mean={sum(sec)/N*1e3:.1f}ms max={sec[-1]*1e3:.0f}ms")
