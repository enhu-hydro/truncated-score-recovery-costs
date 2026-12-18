"""Certificate for ALL completions of ordinary.json, no selection data needed.

Usage: python matching.py [--table] [partial1.json partial2.json ...]
Each optional file is a list of [node_id, "fifth score as a rational"] pairs.
Only the requested files and the adjacent ordinary.json are read.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Assertions are part of this proof. Run without optimization.")
Q = 2**26
eps = F(1,2048)
C = range(5)
data = Path(__file__).with_name("ordinary.json").read_bytes()
assert sha256(data).hexdigest() == "5e16b4cc39a8987795200e5048d58ac8ca5d33acbeac8366f047e83ac6a51c4f"
raw = json.loads(data)
ref = {u:i for u,i,t in raw}
s = {u:{j:F(x) for j,x in t} for u,i,t in raw}
assert len(raw)==len(s)==512
assert all(len(t)==4 and set(t)<set(C) and list(t)==sorted(t, key=lambda j:(-t[j],j)) for t in s.values())
missing = {u:next(iter(set(C)-t.keys())) for u,t in s.items()}
cap = {u:min(t.values()) for u,t in s.items()}
N = sorted(u for u in s if ref[u]==missing[u])
V = set(s)-set(N)
U = sorted(u for u in s if ref[u]==2 and missing[u]==1)
assert len(N)==9 and all(ref[u]==2 for u in N) and len(U)==30
assert N[0]==1354 and N[-1]==19131
worst = {u:{**t, missing[u]:cap[u]} for u,t in s.items()}
D = s[431][2]-s[431][1]
P1 = [(u,) for u in (21775,4493,18961,7212,7340,6585,400,17802)]
P4 = [(5607,), (2364,24237), (16705,)]
families = (P1,P4)
listed = [u for family in families for path in family for u in path]
assert len(set(listed)) == len(listed) == 12 and set(listed) <= V-{431}

def weight(path, start):
    assert ref[path[0]]==start
    dest = [ref[u] for u in path] + [2]
    assert len(set(dest)) == len(dest)
    return sum(s[u][ref[u]]-s[u][dest[k+1]] for k,u in enumerate(path))

L1 = [weight(path,1) for path in P1]
L4 = [weight(path,4) for path in P4]
assert L1 == [F(x,Q) for x in (3297424,4773128,6324846,9004854,9405306,11445384,11469524,11562918)]
assert L4 == [F(x,Q) for x in (7236240,13798440,15368216)]

def cut(p,q):
    # A row can avoid every uncovered path exactly when its reference exceeds
    # this threshold. None represents minus infinity. Values above cap can be clipped.
    def single(u):
        bounds=[]
        if p<len(L1):
            bounds.append(s[u][1]-L1[p])
        if q<len(L4):
            bounds.append(s[u][4]-L4[q])
        return min(cap[u],max(bounds)) if bounds else None
    return tuple(single(u) for u in N)

def adjacency(values):
    return {u:tuple(k for k,(j,w) in enumerate([(1,t) for t in L1]+[(4,t) for t in L4])
                    if values[u] <= s[u][j]-w) for u in N}

def matched(values):
    graph = adjacency(values)
    mate = {}
    def augment(u,seen):
        for k in graph[u]:
            if k in seen:
                continue
            seen.add(k)
            if k not in mate or augment(mate[k],seen):
                mate[k]=u
                return True
        return False
    for u in N:
        augment(u,set())
    assert len(set(mate.values()))==len(mate)
    assert all(k in graph[u] for k,u in mate.items())
    return mate

profiles = {(p,q):cut(p,q) for p,q in product(range(9),range(4)) if p+q<9}
def dominates(a,b):
    # Even if every stricter threshold costs one row, a never costs more.
    return sum(a)<sum(b) and sum(a)+sum(x>y for x,y in zip(profiles[a],profiles[b])) <= sum(b)

core = sorted(b for b in profiles if not any(dominates(a,b) for a in profiles))
assert len(profiles)==30 and len(core)==13
assert all(b in core or any(dominates(a,b) for a in core) for b in profiles)

def prove_cap(p,q):
    # Delete 431, the first p reference-1 path rows, and one row from each
    # of the first q other paths. Impose worst-case rival scores everywhere in V.
    E = {431} | {path[0] for path in P1[:p]} | {path[-1] for path in P4[:q]}
    assert len(E)==1+p+q and E <= V
    wt = {(i,j):min(worst[u][i]-worst[u][j] for u in V-E if ref[u]==i) for i in C for j in C if i!=j}
    # Each arc and its shortest return must have strictly positive total length.
    d = dict(wt)
    for i in C:
        d[i,i] = F(0)
    for j in C:
        for i in C:
            for k in C:
                d[i,k] = min(d[i,k],d[i,j]+d[j,k])
    assert all(d[i,i]==0 for i in C) and all(t+d[j,i]>0 for (i,j),t in wt.items())
    b = tuple(min(cap[u],max(s[u][j]-d[j,2] for j in s[u])) for u in N)
    assert b == profiles[p,q], (p,q,b,profiles[p,q])
    return E,tuple(d[j,2] for j in (0,1,3,4))


def k_formula(values):
    size = len(matched(values))
    cover = min([9]+[sum(key)+sum(values[u]<=x for u,x in zip(N,row)) for key,row in profiles.items()])
    reduced = min([9]+[sum(key)+sum(values[u]<=x for u,x in zip(N,profiles[key])) for key in core])
    assert size==cover==reduced
    return 1+size

def prove(table=False):
    A = tuple(F(t,1000) for t in (-119,-46,0,-164,-76))
    W = (F(-3,25),D,F(0),F(-7,50),F(-27,500))
    # A can match all visible-reference rows except 431.
    for u in V-{431}:
        i=ref[u]
        assert all(s[u][i]+A[i] > worst[u][j]+A[j] for j in C if j!=i)
    # Any recovery of 431 misses at least 89 rows. W attains the exact bound.
    assert ref[431]==1 and D==F(2978537,33554432)
    T = {u for u in s if ref[u]==2} - set(U)
    assert len(T)==89 and all(worst[u][2]-s[u][1] <= D for u in T)
    for u in V-set(T)-set(U):
        i=ref[u]
        for j in C:
            if i==j:
                continue
            gap=s[u][i]+W[i]-worst[u][j]-W[j]
            assert gap>0 or (gap==0 and i<j)
    for u in U:
        assert all(s[u][2]+W[2]>s[u][j]+W[j] for j in (0,3,4))
        assert s[u][2]-D+eps < cap[u]
    print("Visible-record certificate | right paths",len(L1),"+",len(L4),"| left rows",len(N))
    print("Prefix covers below size nine",len(profiles),"| retained after dominance",len(core))
    if table:
        print("p q d02 d12 d32 d42 (all distances multiplied by 2^26)")
    for p,q in core:
        E,d = prove_cap(p,q)
        if table:
            print(p,q,*(str(t*Q) for t in d))
    hi = {u:cap[u]-eps for u in N}
    lo = {u:cap[u]-1 for u in N}
    assert adjacency({u:cap[u] for u in N})==adjacency(hi)
    assert adjacency(hi)=={u:((0,) if u==19131 else ()) for u in N}
    assert all(v==tuple(range(11)) for v in adjacency(lo).values())
    # Simultaneously pivotal assignments. Only row 1354 is special.
    x = cap[1354]-F(1,16)
    lowbase = {**hi,1354:x}
    highbase = {**lo,1354:x}
    assert adjacency(lowbase)[1354]==(0,) and k_formula(lowbase)==2
    assert k_formula(highbase)==10
    assert all(k_formula({**lowbase,u:lo[u]})==3 for u in N)
    assert all(k_formula({**highbase,u:hi[u]})==9 for u in N)
    print("Every missing reference is pivotal at a common k=2 and a common k=10 assignment.")
    print("All real completions: k=1+matching, k_431=89+conflicts. PASS")

def read_part(paths):
    given={}
    for path in paths:
        for u,t in json.loads(Path(path).read_bytes()):
            assert u in ref and u not in given
            value = F(t)
            row = {**s[u],missing[u]:value}
            assert sorted(row,key=lambda j:(-row[j],j))[:4] == list(s[u])
            given[u]=value
    return given

def interval(given):
    lowk = k_formula({u:given.get(u,cap[u]-eps) for u in N})
    highk = k_formula({u:given.get(u,cap[u]-1) for u in N})
    p=sum(s[u][2]-given[u]<=D for u in U if u in given)
    g=sum(s[u][2]-given[u]> D for u in U if u in given)
    return (lowk,highk),(89+p,119-g),(89+p-highk,119-g-lowk)

if __name__=="__main__":
    args=sys.argv[1:]
    prove("--table" in args)
    fixed=read_part([p for p in args if p!="--table"])
    k,v,L=interval(fixed)
    print("Known fifth scores",len(fixed),"| k",k,"| k_431",v,"| L_431",L)
    print("Is 100 enough?", "yes" if L[1]<=100 else "no" if L[0]>100 else "unresolved")
