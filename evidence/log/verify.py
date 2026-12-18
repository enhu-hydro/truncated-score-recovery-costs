"""Rational certificate checks for one archived table. Python 3.10+, standard library only.

Usage: python verify.py plain|reference|actual [directory]. No optimizer, CSV or network.
Each level may run in isolation with only its named inputs. See the proof for quantifiers.
"""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run without -O. Assertions are part of the verifier.")
if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("plain", "reference", "actual"):
    raise SystemExit(__doc__)
mode = sys.argv[1]
root = Path(sys.argv[2]) if len(sys.argv) == 3 else Path(__file__).parent
C = range(5)
D = F(2978537, 33554432)
eps = F(1, 2048)
A = tuple(F(z, 1000) for z in (-119, -46, 0, -164, -76))
B = tuple(F(z, 1000) for z in (-120, -67, 0, -173, -85))
W = (F(-120, 1000), D, F(0), F(-140, 1000), F(-54, 1000))
digest = {
    "ordinary": "5e16b4cc39a8987795200e5048d58ac8ca5d33acbeac8366f047e83ac6a51c4f",
    "nine":     "74992594cb2dbcc9255f76369f85c971ff0891bd4046b487047b189a44121d28",
    "thirty":   "93db010492920bf15ec9f82e2e3096b88c7eadaf95e87f669fd95d343f00dfc4",
}

def read(name):
    b = (root / (name + ".json")).read_bytes()
    assert sha256(b).hexdigest() == digest[name], name
    print("Input", name, sha256(b).hexdigest())
    return json.loads(b)

rows = read("ordinary")
r = {u:i for u,i,row in rows}
assert len(r) == len(rows) == 512 and set(r.values()) == set(C)
s = {u:{j:F(t) for j,t in row} for u,i,row in rows}
for u,t in s.items():
    assert len(t) == 4 and set(t) < set(C)
    assert list(t) == sorted(t, key=lambda j: (-t[j],j))
h = {u:next(iter(set(C) - t.keys())) for u,t in s.items()}
cap = {u:min(t.values()) for u,t in s.items()}
N = {u for u in r if r[u] == h[u]}
R = N - {19131}
U = {u for u in r if r[u] == 2 and h[u] == 1}
T = {u for u in r if r[u] == 2} - U
assert N == {1354,8909,13685,15339,15916,18115,18286,18425,19131}
assert all(r[u] == 2 for u in N)
assert len(R) == 8 and len(U) == 30 and len(T) == 89 and N <= T
print("Missing reference", sorted(N))
print("Unresolved 2-versus-1 comparisons", sorted(U))

def filled(given):
    # May overestimate the omitted score. Only use as an upper bound.
    return {u:{**s[u], h[u]:given.get(u,cap[u])} for u in r}

def reveal(name, ids):
    records = read(name)
    v = {u:F(t) for u,t in records}
    assert set(v) == ids and len(records) == len(v)
    for u,t in v.items():
        row = {**s[u], h[u]:t}
        assert sorted(row, key=lambda j:(-row[j],j))[:4] == list(s[u])
    return v

def win(row, b):
    return min(C, key=lambda i:(-row[i]-b[i],i))

def threshold(u, b):
    assert u in N and b[2] == 0
    return max(s[u][j]+b[j] for j in s[u])

def gap(u):
    return s[u][2] - s[u][1]

def true_pair(left, right):
    assert r[left] == 1 and r[right] == 2
    assert {1,2} <= s[left].keys() and 1 in s[right]
    return gap(left) >= upper[right][2]-s[right][1]

upper = filled({})
assert r[431] == 1 and gap(431) == D
assert true_pair(431,12017) and true_pair(21775,19131)
assert true_pair(431,11491)
assert all(upper[u][2]-s[u][1] <= D for u in T)
partners = [u for u in sorted(r) if r[u]==1 and u not in (431,21775)
            and 2 in s[u] and gap(u)>-1][:8]
assert len(partners) == 8 and not (set(partners) & (N | {431,12017,11491,21775}))
print("Disjoint partners for low missing references", partners)
for u in R:
    assert cap[u]-1-s[u][1] <= -1
    assert cap[u]-eps > threshold(u,A)
assert threshold(19131,A) > cap[19131]
assert {u for u in r if u not in N and win(upper[u],A) != r[u]} == {431}
assert win(upper[431],A) == 2 and 2 in s[431]
# Unconstrained upper witness with any chosen subset of R low: at most 2+|low| errors.
# The two permanent pairs plus different partners for the low rows force the reverse bound.
print("k range", (2,10))

tight = []
for u,i in r.items():
    if i != 2:
        assert i in s[u]
        for j in C:
            if i == j:
                continue
            delta = s[u][i]+W[i]-upper[u][j]-W[j]
            assert delta > 0 or (delta == 0 and i < j)
            if delta == 0:
                tight.append((u,i,j))
    elif u in U:
        for j in (0,3,4):
            assert s[u][2]+W[2] > s[u][j]+W[j]
        for step in (-eps,eps):
            hidden = s[u][2]-(D+step)
            assert hidden < cap[u]
            assert (win({**s[u],1:hidden},W)==2) == (step>0)
assert tight==[(431,1,2)]
clearance = min((D-s[u][2]+cap[u],u) for u in U)
assert clearance == (F(2553,4194304),1166) and clearance[0] > eps
assert s[7576][0]-s[7576][2]==F(244379,2097152)
assert F(1,10)<s[7576][0]-s[7576][2]<F(3,25)
assert partners[:3]==[143,161,400]
print("W tie",tight,"min U clearance",*clearance)
grid = {(2+i,89+j) for i in range(9) for j in range(31)}
assert len(grid)==279 and {v-k for k,v in grid} == set(range(79,118))
print("k_431 range (89,119), product size 279, loss range (79,117)")
lengths = (6,6,6,8,7)
def sum_bound(row):
    x = [-lengths[j]*row[j] for j in C]
    assert min(x)>0
    return sum(1/(1+z+z*z/2) for z in x)
mass = max((sum_bound(upper[u]),u) for u in r)
assert mass[0] < F(4,5) and mass[1] == 3962
print("Worst mass upper bound (rounded)", round(float(mass[0]),9), "at", mass[1])

if mode=="plain":
    print("PASS plain")
    sys.exit(0)


nine = reveal("nine", N)
bound = filled(nine)
known = {u:{**t,2:nine[u]} if u in N else t for u,t in s.items()}

def paths(exceptions):
    # Use only comparisons for rows required to win and for known rivals.
    arc = {(i,j):min((known[u][i]-known[u][j],u) for u in r
                     if r[u]==i and u not in exceptions and j in known[u])
           for i in C for j in C if i != j}
    d = {e:t[0] for e,t in arc.items()}
    route = {e:[t[1]] for e,t in arc.items()}
    for i in C:
        d[i,i] = F(0)
        route[i,i] = []
    for k in C:
        for i in C:
            for j in C:
                if d[i,k]+d[k,j] < d[i,j]:
                    d[i,j] = d[i,k]+d[k,j]
                    route[i,j] = route[i,k]+route[k,j]
    # Check all returned paths, including the endpoints of the concatenated arcs.
    for (i,j),path in route.items():
        assert (i != j) or (d[i,j] == 0 and not path)
        cur = i
        total = F(0)
        for pos,u in enumerate(path):
            nxt = r[path[pos+1]] if pos+1 < len(path) else j
            assert u not in exceptions and r[u]==cur and nxt in known[u]
            total += known[u][cur]-known[u][nxt]
            cur = nxt
        assert cur==j and total==d[i,j]
    return d,route

def errors(table,b):
    return {u:win(table[u],b) for u in table if win(table[u],b) != r[u]}

for tag,b,E in (("A",A,{431:2,19131:1}), ("B",B,{431:2,21775:2})):
    assert errors(bound,b) == E
    d,route = paths(E)
    hidden = min((known[u][r[u]]-cap[u]-d[r[u],h[u]],u)
                 for u in r if u not in N and u not in E)
    assert hidden == (F(410677,16777216),8331) and hidden[0]>0
    other = min((known[u][j]-bound[u][k]-d[j,k],u,j,k)
                for u,j in E.items() for k in C if k!=j)
    assert other[0] == F(112329 if tag=="A" else 246515,16777216) > 0
    v = hidden[1]
    print(tag,"min hidden slack",*hidden,"path",route[r[v],h[v]])
    print(tag,"min loser slack",*other,"path",route[other[2],other[3]])
    # The conditions outside E force the claimed prediction on every member of E.

min_margin = min((nine[u]-threshold(u,A),u) for u in R)
assert min_margin == (F(6422177,2097152000),18115)
for u in sorted(R):
    t1,t2 = threshold(u,A),threshold(u,B)
    assert t2 < t1 < nine[u] <= cap[u]
    z = (t1+t2)/2
    assert z < cap[u]
    assert win({**s[u],2:z},A) != 2 and win({**s[u],2:z},B) == 2
    # z changes the set of optimum shifts even at the same k.
    # Setting this reference to cap-1 instead forces a third independent miss.
assert cap[19131]-1-s[19131][1] <= -1
assert win({**s[19131],2:cap[19131]-1},B) != 2
assert win({**s[19131],2:cap[19131]-1},A) == 1
assert len(partners)>=3
# Those first three reference-1 partners conflict with this lowered 19131.
print("Each of nine reference lookups is necessary for the entire optimum set.")
print("Two optimum output vectors. Net loss at 431: (87,117)")
if mode=="reference":
    print("PASS reference")
    sys.exit(0)

thirty = reveal("thirty", U)
P = {u for u in U if s[u][2]-thirty[u] <= D}
G = U-P
assert len(P)==25 and G=={1166,2720,9040,9636,20834}
assert not (N & U)
assert set(errors(filled({**nine,**thirty}),W))==T|P
a_min = len(R)+len(P)
b_min = len(G)
assert (79+a_min,117-b_min) == (112,112)
print("Non-conflicts",sorted(G))
print("B*, B_431, L_431",512-2,512-89-len(P),89+len(P)-2)
print("Certificate sizes: k*=8, optima=9, k_431=30, loss=38, price vector=39")

# A finite check of the algebra for every count triple on the archived instance.
# No unidentified fifth score outside N and U is needed by this verifier.
triples = [(a,p,g) for a in range(9) for p in range(26) for g in range(6)]
for a,p,g in triples:
    lo,hi=79+a+p,117-g
    assert lo <= 112 <= hi
    assert hi-lo == 38-a-p-g
    assert (lo==hi) == ((a,p,g)==(8,25,5))
    assert (lo>100) == (a+p>=22)
for t in range(119):
    sizes = [a+p+g for a,p,g in triples if 79+a+p>t or 117-g<=t]
    assert min(sizes) == (max(0,t-78) if t<112 else max(0,117-t))
print("Threshold t=100: 22 actual favorable cells, or 14 conflicts after nine.")
print("PASS actual")
