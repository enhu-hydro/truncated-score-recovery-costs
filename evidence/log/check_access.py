"""Deterministic logic checks for the matching reduction. No model calls."""
from access import Access, Realized, Certificate, mincost, flexible, expandable, matching
from itertools import combinations, product
from functools import lru_cache
from fractions import Fraction as F
from pathlib import Path
import json
if not __debug__:
    raise RuntimeError("Use Python without -O.")
here=Path(__file__).resolve().parent
def data(name):
    return json.loads((here/name).read_bytes())

# Check the minimum graph recognized before the first lookup.
audit=Access(Certificate(data('ordinary.json'),431))
depth=audit.depth()
assert depth['all_budget_bounds']==[39,39] and depth['last_budget']==116
assert depth['exact_value_depth']==39 and set(depth['flexible_at_minimum'])==set(audit.N)

# Supplied replies, then every threshold of the archived formula, including
# endpoints, with the reference and rival labels paid for separately.
true={u:F(y) for p in ['nine.json','thirty.json'] for u,y in data(p)}
observed=Realized(audit,true)
assert observed.cost==112
assert set(observed.exact())=={u for u,y in data('examples/actual_38.json')}
assert list(observed.budget(100))==[u for u,y in data('examples/actual_22.json')]
for t in range(77,120):
    assert len(observed.budget(t))==max(0,t-78 if t<112 else 117-t)
assert observed.remaining(observed.budget(100))==(101,117)
constructed=Realized(audit,{u:F(y) for u,y in data('examples/constructed_39.json')})
assert constructed.cost==101 and len(constructed.budget(100))==23
assert len(constructed.exact())==39
print('PASS depth, all thresholds, realized and constructed witnesses.')

def powerset(xs):
    for k in range(len(xs)+1):
        for z in combinations(xs,k):
            yield frozenset(z)

# Truth tables for finite adjacency choices, irrespective of score origin.
# A single purchase brings all the neighbors of a row. Compare with a direct
# decision tree and all subsets of positions. Exhausts chains on two paths.
all_right=frozenset([0,1])
chains=[[all_right],[set(),all_right],[{0},all_right],[{1},all_right],
        [set(),{0},all_right],[set(),{1},all_right]]
class Stub:
    def __init__(self,levels):
        self.N=tuple(range(len(levels)))
        self.U=(len(levels),)
        self.i,self.j,self.D=0,1,0
        self.s={self.U[0]:{0:0}}
        self.T=set(range(len(levels)+2))
        self.base=len(self.T)-1
        self.sizes={}
        for ids in product(*(range(len(l)) for l in levels)):
            e=[levels[u][j] for u,j in enumerate(ids)]
            # Count matchings by definition, without using matching().
            best=max(sum(j is not None for j in z)
                     for z in product(*[[None]+list(x) for x in e])
                     if len({j for j in z if j is not None})==sum(j is not None for j in z))
            for p in (0,1):
                self.sizes[tuple(-j for j in ids)+(p-1,)]=self.base+p-best
    def ranges(self,replies):
        good=[v for key,v in self.sizes.items() if all(key[u]==j for u,j in replies.items())]
        return (None,None,(min(good),max(good)))
    def tree(self,t):
        @lru_cache(None)
        def solve(states,unread):
            if len({self.sizes[x]<=t for x in states})==1:
                return 0
            return 1+min(max(solve(tuple(x for x in states if x[u]==j),unread-{u})
                             for j in {x[u] for x in states}) for u in unread)
        return solve(tuple(self.sizes),frozenset(self.N+self.U))

def truth(levels,check_realized):
    cert=Stub(levels)
    a=Access.__new__(Access)
    a.cert=cert
    a.N=cert.N
    a.U=cert.U
    a.base=cert.base
    a.levels=dict(enumerate(levels))
    a.cap={u:l[0] for u,l in a.levels.items()}
    a.top=min(len(a.N),2)
    a.floor=matching(a.cap)
    a.lo,a.hi=cert.ranges({})[2]
    a.breaks={u:{j:-next(p for p,z in enumerate(chain) if j in z) for j in all_right}
              for u,chain in a.levels.items()}
    a.profiles=lambda:powerset(all_right)
    d=a.depth()
    lo,hi=d['all_budget_bounds']
    for t in range(a.lo,a.hi):
        h=cert.tree(t)
        assert lo<=h<=hi
        if t==a.hi-1:
            assert h==lo
    if check_realized:
        for entry,c in cert.sizes.items():
            full=dict(enumerate(entry))
            r=Realized(a,full)
            assert c==r.cost
            cells=[(len(S),*cert.ranges({u:entry[u] for u in S})[2])
                   for S in powerset(full)]
            assert len(r.exact())==min(k for k,l,h in cells if l==h)
            for t in range(a.lo-1,a.hi+1):
                assert len(r.budget(t))==min(k for k,l,h in cells if l>t or h<=t)
for n in (1,2,3):
    for levels in product(chains,repeat=n):
        truth(levels,n<=2)
# A deficient graph with a nontrivial compulsory part.
truth([chains[2],chains[1],chains[3]],True)
# A reassignment is required to achieve the full matching at min cost.
assert mincost({1:{1,2},2:{1}},{1:{1,2},2:set()})[2]==(2,)
print('PASS finite matching truth tables against direct decision trees and disclosure subsets.')
