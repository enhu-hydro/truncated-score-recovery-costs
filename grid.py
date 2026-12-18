'''Exact finite-grid recovery-cost solver implementing Theorem 8 of the article.

Each input row has the form (reference, [(class, integer_score), ...]) sorted by
decreasing score with ties broken toward smaller class index over grid levels
0, ..., D - 1, while additive class offsets vary over R^C. Uses exact integer
potentials without floating-point tolerances; intended for small instances.
'''
from itertools import product
from functools import lru_cache

def offsets(c,d):
    # Each strict winner system has a witness on this scaled lattice.
    r=(c-1)*(c*(d-1)+1)
    for first in range(c):
        axes=[range(-r,0) if j<first else (0,) if j==first else range(-r,1) for j in range(c)]
        yield from product(*axes)

def options(c,d,row):
    ref,top=row
    if ref not in range(c) or not top or len(set(i for i,_ in top))!=len(top):
        raise ValueError('invalid row')
    if list(top)!=sorted(top,key=lambda t:(-t[1],t[0])):
        raise ValueError('log priority')
    vals=dict(top)
    if any(i not in range(c) or type(v)!=int or v not in range(d) for i,v in top):
        raise ValueError('out of range')
    j,f=top[-1]
    out=list(product(*[(vals[i],) if i in vals else range(f+int(i>j)) for i in range(c)]))
    if not out:
        raise ValueError('empty completion domain')
    return out

def margins(r,s):
    return tuple(s[r]-t for t in s)

def win(r,m,b):
    return int(all(len(b)*v+b[r]-b[j] >= int(j<r) for j,v in enumerate(m)))

def solve(c,d,rows,v=0):
    if c<2 or d<1 or v not in range(len(rows)) or len({len(t) for r,t in rows})!=1:
        raise ValueError('invalid log')
    dom=[(r,tuple(margins(r,s) for s in options(c,d,row))) for row in rows for r in [row[0]]]
    # Representatives giving the same winners for the input can be merged.
    keys=list(dict.fromkeys((r,m) for r,mm in dom for m in mm))
    idx={k:i for i,k in enumerate(keys)}
    points=list(dict.fromkeys(tuple(win(r,m,b) for r,m in keys) for b in offsets(c,d)))
    @lru_cache(None)
    def least(r,mm,x):
        ok=[m for m in mm if x[idx[r,m]]] or mm
        lo=tuple(map(min,zip(*ok)))
        assert lo in ok
        return idx[r,lo]
    r,queries=dom[v]
    union=set()
    for q in queries:
        iq=idx[r,q]
        lower,upper=len(rows),-1
        for x in points:
            ids=[least(rr,mm,x) for u,(rr,mm) in enumerate(dom) if u!=v]+[iq]
            def fit(b):
                return sum(b[i] for i in ids)
            upper=max(upper,fit(x)-max(fit(y) for y in points if y[iq]))
            if x[iq]:
                lower=min(lower,max(map(fit,points))-fit(x))
        assert 0<=lower<=upper
        union.update(range(lower,upper+1))
    return sorted(union)

def tight(c,d,n):
    if c<3 or n<1 or d<1:
        raise ValueError
    p=min(d,n//2)
    if p<=1:
        return [(0,[(i,0) for i in range(c-1)])]*n
    rows=[(0,[(i,p-1) for i in range(c-1)])]
    for t in range(p-1):
        top=[(0,t+1)]+[(i,1) for i in range(2,c)]
        rows+=[(c-1,top)]*(2+int(t==p-2)+(n-2*p)*int(t==0))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Cost set for the tight finite-grid construction.')
    p.add_argument('C',type=int);p.add_argument('D',type=int);p.add_argument('n',type=int)
    a=p.parse_args()
    print(solve(a.C,a.D,tight(a.C,a.D,a.n)))
