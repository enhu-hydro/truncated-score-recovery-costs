"""Unit checks of Theorem 1 with normalized class probabilities.

Use log base 16, including for the biases. All masses at the selected
thresholds are rational. Feasibility is checked by multiplication around
cycles, with no logarithm evaluation or score-domain solver.
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gaps import make_log

if not __debug__:
    raise RuntimeError('Run without -O.')

def power(x):
    assert F(4*x).denominator==1
    return F(2)**int(4*x)

def table(A,C,K,a):
    assert 2<=K<=C-2
    proto=[(1,{1:0,2:3})]+make_log(A)
    rows=[]
    for i,row in proto:
        rows.append((i,{**row,**{j:1 for j in range(3,K+1)}}))
    for h in range(3,C):
        extra=[j for j in range(1,C) if j!=h][:K-2]
        rows.append((0,{0:0,h:4,**{j:-2 for j in extra}}))
    visible=[]
    completed=[]
    for u,(i,shown) in enumerate(rows):
        assert i in shown and len(shown)==K
        mass={j:power(x) for j,x in shown.items()}
        budget=min(mass.values())
        total=sum(mass.values())+budget
        if u==0:
            mass[0]=power(-a)
            budget-=mass[0]
        hidden=set(range(C))-mass.keys()
        assert hidden and budget>0
        for j in hidden:
            mass[j]=budget/len(hidden)
        p=[mass[j]/total for j in range(C)]
        ordered=sorted(range(C),key=lambda j:(-p[j],j))
        assert sum(p)==1 and set(ordered[:K])==set(shown)
        visible.append((i,tuple((j,p[j]) for j in ordered[:K])))
        completed.append((i,p))
    return tuple(visible),completed

def can_match(rows,C):
    # Shortest products. Strict cycles must have product > 1.
    d=[[None]*C for _ in range(C)]
    for i,p in rows:
        for j in range(C):
            if i!=j:
                x=p[i]/p[j]
                if d[i][j] is None or x<d[i][j]:
                    d[i][j]=x
    for k in range(C):
        for i in range(C):
            if d[i][k] is not None:
                for j in range(C):
                    if d[k][j] is not None:
                        x=d[i][k]*d[k][j]
                        if d[i][j] is None or x<d[i][j]:
                            d[i][j]=x
        if any(d[j][j] is not None and d[j][j]<=1 for j in range(C)):
            return False
    return True

def count(rows,C,forced):
    for m in range(len(rows),0,-1):
        for I in combinations(range(len(rows)),m):
            if forced and 0 not in I:
                continue
            if can_match([rows[i] for i in I],C):
                return m
    raise AssertionError('missing nonempty fit')

def verify(A,C,K):
    logs=set()
    attained=set()
    for a in (F(1,4),F(1),F(5,4)):
        top,rows=table(A,C,K,a)
        logs.add(top)
        M=count(rows,C,False)
        B=count(rows,C,True)
        assert M==len(rows)-1 and M-B==(A[-1] if a<=1 else A[0])
        attained.add(M-B)
    assert len(logs)==1 and attained==set(A)

verify([1,3],4,2)
verify([0,3],4,2)
verify([1,3],5,3)
print('PASS normalized mass, identical logs, cutoff, equality and adjacent sides by exact products.')
