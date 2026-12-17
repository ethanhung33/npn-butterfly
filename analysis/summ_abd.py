import sys
for p in sys.argv[1:]:
    rows=[l.split() for l in open(p) if not l.startswith('#')]
    L=sorted(int(r[1]) for r in rows); S=sorted(int(r[2]) for r in rows); N=len(rows)
    q=lambda a,f:a[min(N-1,int(f*N))]
    cap=sum(int(r[3]) for r in rows)
    print(f"{p}: n={rows[0][0]} N={N} leaves med={q(L,.5)} p90={q(L,.9)} p99={q(L,.99)} max={L[-1]} | >1e3: {sum(x>1e3 for x in L)/N:.1%} >1e5: {sum(x>1e5 for x in L)/N:.2%} capped={cap} ({cap/N:.2%}) | sigEvals med={q(S,.5)} p99={q(S,.99)} max={S[-1]}")
