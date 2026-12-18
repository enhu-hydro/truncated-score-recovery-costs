"""Exact finite verification of the constructions in Theorem 1.

This is a small symbolic feasibility checker, not a statistical test. It eliminates the
one positive real query parameter and bounds every other hidden score simultaneously.
A call may request a small finite nonnegative set, e.g. python gaps.py 1 4 9.
"""
from fractions import Fraction as F
from itertools import combinations,permutations
import sys

if not __debug__:
    raise RuntimeError("Use assertions.")
C=range(3)
cycles=[(i,)+p+(i,) for i in C for size in (1,2) for p in permutations(range(i+1,3),size)]
assert len(cycles)==5

def make_log(A):
    # Every blank is a hidden rival. The query is separate (class 1, scores -a,0,3).
    rows=[(2,{1:-1,2:0})]*A[0]+[(0,{0:0,1:0}),(0,{0:0,2:F(1,4)}),(2,{0:F(-1,2),2:0})]
    for j in range(1,len(A)):
        rows.extend([(0,{0:0,1:j})]*(A[-j]-A[-j-1]))
    assert len(rows)==A[-1]+3
    return rows

def limits(rows,cap):
    # Input is a subset of non-query rows to be matched.
    # A fixed edge weight is stored even when another edge with the same endpoints
    # depends on a. The variable query edge 1 -> 0 has weight a.
    fixed={(1,2):-3}
    for i,t in rows:
        for j in C:
            if i==j or (j not in t and not cap):
                continue
            val=t[i]-t.get(j,min(t.values()))
            fixed[i,j]=min(fixed.get((i,j),val),val)
    bound=0
    for cyc in cycles:
        edges=list(zip(cyc,cyc[1:]))
        if all(e in fixed for e in edges) and sum(fixed[e] for e in edges)<=0:
            return None
        if (1,0) in edges:
            tail=[e for e in edges if e!=(1,0)]
            if all(e in fixed for e in tail):
                bound=max(bound,-sum(fixed[e] for e in tail))
    return bound   # selected rows and v are jointly feasible iff a > bound

def envelope(rows,cap):
    # For each number of desired other agreements, return the strict lower threshold on a.
    out={}
    for n in range(len(rows)+1):
        for subset in combinations(rows,n):
            l=limits(subset,cap)
            if l is not None:
                out[n]=min(out.get(n,l),l)
    return out

def check(values):
    A=sorted(set(values))
    if not A or A[0]<0:
        raise ValueError('Require a nonempty set of nonnegative integers')
    log=make_log(A)
    # Theorem 1 gives k=1. Check existence uniformly even at pessimistic caps.
    x=max(0,len(A)-1)
    y=F(x)-F(1,4)
    for i,t in log:
        b=(x,0,y)
        assert min(C,key=lambda j:(-t.get(j,min(t.values()))-b[j],j))==i
    # The cost at every a>0 is squeezed between the same two functions.
    lo,hi=envelope(log,True),envelope(log,False)
    assert lo==hi
    # Forcing v always sacrifices at least p+1 other rows, including when p=0.
    assert max(hi)==len(log)-1-A[0]
    cuts=sorted(set(lo.values()))
    # A strict lower threshold. Evaluate each right side as the set {l <= cut}.
    # Equality belongs to the preceding interval, including a positive final endpoint.
    obtained=sorted({len(log)-1-max(n for n,l in lo.items() if l<=t) for t in cuts})
    assert obtained==A
    print("Rows",len(log)+1,"| a>0, additional boundaries",cuts[1:],"| attainable",obtained)

if __name__=='__main__':
    if len(sys.argv)>1:
        check([int(x) for x in sys.argv[1:]])
    else:
        check([0])
        check([0,3])
        check([1])
        check([1,3])
        check([1,4,9])
