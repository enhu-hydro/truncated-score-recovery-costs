"""Independent all-simple-path check. Integer arithmetic only after lossless input conversion.

This file does not import matching.py, read actual reveals, or use Floyd-Warshall.
It verifies a lower graph by deriving exactly the same lower envelope from robust
feasibility and a comparison deletion argument. Run next to ordinary.json.
"""
from pathlib import Path
from fractions import Fraction
from hashlib import sha256
from itertools import permutations,product
import json

if not __debug__:
    raise RuntimeError("Assertions must be active")

scale=2**26
def grid(x):
    value=Fraction(x)*scale
    assert value.denominator==1
    return value.numerator

blob=Path(__file__).with_name("ordinary.json").read_bytes()
assert sha256(blob).hexdigest()=="5e16b4cc39a8987795200e5048d58ac8ca5d33acbeac8366f047e83ac6a51c4f"
data=json.loads(blob)
C=range(5)
r={u:i for u,i,s in data}
v={u:{j:grid(y) for j,y in t} for u,i,t in data}
f={u:min(t.values()) for u,t in v.items()}
N=sorted(u for u in r if r[u] not in v[u])
assert len(N)==9 and {r[u] for u in N}=={2}
V=set(v)-set(N)
cycles=[(i,)+w+(i,) for i in C for length in range(1,5) for w in permutations(range(i+1,5),length)]
paths=[w+(2,) for length in range(1,5) for w in permutations((0,1,3,4),length)]
assert (len(cycles),len(paths))==(84,64)
sources=(0,1,3,4)
def length(w,p):
    return sum(w[i,j] for i,j in zip(p,p[1:]))

# (p,q) and the distances from the four other classes to 2 printed in the supplement.
printed=[
 (0,0,52146560,3297424,16698216,7236240),
 (1,0,52146560,4773128,16698216,7236240),
 (1,1,52146560,4773128,16698216,13798440),
 (2,0,52146560,6324846,16698216,7236240),
 (2,1,52146560,6324846,16698216,13798440),
 (3,0,52146560,9004854,16698216,7236240),
 (3,1,52146560,9004854,16698216,13798440),
 (4,1,52146560,9405306,16698216,13798440),
 (5,1,52146560,11445384,16698216,13798440),
 (5,2,52146560,11445384,18340924,15368216),
 (6,1,52146560,11469524,16698216,13798440),
 (6,2,52146560,11469524,18340924,15368216),
 (7,1,52146560,11562918,16698216,13798440)]
front=sorted((v[u][1]-v[u][2],u) for u in V-{431} if r[u]==1 and 2 in v[u])[:8]
assert [i for _,i in front]==[21775,4493,18961,7212,7340,6585,400,17802]
eps1=[w for w,_ in front]
eps4=[v[5607][4]-v[5607][2],
      v[2364][4]-v[2364][3]+v[24237][3]-v[24237][2],
      v[16705][4]-v[16705][2]]
assert eps4==[7236240,13798440,15368216]
assert [r[u] for u in (5607,2364,24237,16705)]==[4,4,3,4]
core=[]
for p,q,*ds in printed:
    E={431}|{u for w,u in front[:p]}|set([5607,24237,16705][:q])
    assert len(E)==1+p+q
    survivors=V-E
    weights={(i,j):min(v[u][i]-v[u].get(j,f[u]) for u in survivors if r[u]==i)
             for i,j in permutations(C,2)}
    assert min(length(weights,cycle) for cycle in cycles)>0
    dist={j:min(length(weights,path) for path in paths if path[0]==j) for j in sources}
    assert [dist[j] for j in sources]==ds
    required=[min(f[u],max(v[u][j]-dist[j] for j in sources)) for u in N]
    core.append((p+q,required))

# For any of the 36 prefix choices, after capping the total by 9, some
# upper construction is at least as good pointwise in the 9 unknown scores.
for p,q in product(range(9),range(4)):
    if p+q>=9:
        continue
    req=[min([f[u]]+[max([v[u][1]-t for t in eps1[p:]]+[v[u][4]-t for t in eps4[q:]])]) for u in N]
    assert min(c+sum(x>y for x,y in zip(need,req)) for c,need in core)<=p+q
print("PASS 13 profiles x 84 cycles and 64 paths. All prefix choices covered.")

# Proof of the matching formula by an additional, independent lower envelope
# over arbitrary deletions. Optimistic missing rival edges are entirely absent.
rank={(i,j):sorted((v[u][i]-v[u][j],u) for u in V if r[u]==i and j in v[u])
      for i,j in permutations(C,2)}
seen=set()
INF=10**14
assert max(abs(x) for t in v.values() for x in t.values())*1000 < INF
def branch(excluded):
    if len(excluded)>=10 or excluded in seen:
        return
    seen.add(excluded)
    light={edge:next((entry for entry in seq if entry[1] not in excluded),(INF,None))
           for edge,seq in rank.items()}
    w={edge:val for edge,(val,node) in light.items()}
    # If this subset contains an impossible cycle, any feasible subset below it
    # deletes at least one witness. Branch on the witnesses, not all rows.
    bad=next((path for path in cycles if length(w,path)<=0),None)
    if bad:
        recurse=[bad]
    else:
        # For each missing reference choose a single path giving the strongest
        # lower threshold. Retaining those paths cannot relax any threshold.
        # When no path exists, the corresponding lower bound is minus infinity.
        distances=[(length(w,path),path) for path in paths if length(w,path)<INF//2]
        if not distances:
            assert len(excluded)>=10
            return
        support=[max((v[u][path[0]]-d,path) for d,path in distances) for u in N]
        req=[min(f[u],val) for (val,path),u in zip(support,N)]
        assert min(1+c+sum(x>y for x,y in zip(need,req)) for c,need in core)<=len(excluded)
        recurse=[path for val,path in support]
    children={light[e][1] for path in recurse for e in zip(path,path[1:])}
    assert None not in children
    for u in sorted(children):
        branch(excluded|{u})

# 431 cannot be matched by a solution below ten misses, as 89 visible conflicts imply.
d=v[431][2]-v[431][1]
assert len([u for u in r if r[u]==2 and 1 in v[u] and v[u].get(2,f[u])-v[u][1]<=d])==89
branch(frozenset({431}))
print("PASS optimistic graph deletion lower bound, branches checked",len(seen))
