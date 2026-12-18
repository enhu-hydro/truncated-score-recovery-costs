"""Find an exact certificate from an ordinary top-(C-1) input. No row constants or auxiliary files.

python -I -S -B log/derive.py log/ordinary.json 431
python -I -S -B log/derive.py log/ordinary.json 431 log/examples/actual_22.json

A sufficient test, not an implementation of general arrangement enumeration.
All failure exits mean that this derivation did not establish a result.
Scores must be rationals (strings or integers). Smaller class wins ties.
"""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

class Inconclusive(ValueError):
    pass

def require(test,msg):
    if not test:
        raise Inconclusive(msg)

def rat(value):
    require(type(value) in (str,int),'use rational strings or integers')
    return F(value)

def graph(C,arcs):
    # Shortest paths with exact arithmetic. Store the row witnessing each edge.
    d={(j,j):(F(0),()) for j in C}
    for a,b,c,row in arcs:
        cand=(c,(row,))
        if (a,b) not in d or cand<d[a,b]:
            d[a,b]=cand
    for j in C:
        for a in C:
            if (a,j) not in d:
                continue
            for b in C:
                if (j,b) not in d:
                    continue
                val=(d[a,j][0]+d[j,b][0],d[a,j][1]+d[j,b][1])
                if (a,b) not in d or val<d[a,b]:
                    d[a,b]=val
        require(all(d[h,h][0]==0 for h in C),'negative cycle')
    for a,b,c,row in arcs:
        if (b,a) in d:
            require(c+d[b,a][0]>0,'nonpositive cycle in the cap graph')
    return d

def matching(edges):
    owner={}
    def try_left(u,seen):
        for j in edges[u]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or try_left(owner[j],seen):
                owner[j]=u
                return True
        return False
    for u in edges:
        try_left(u,set())
    return len(owner)

class Certificate:
    def __init__(self,data,v):
        require(data,'empty log')
        self.r=r={u:j for u,j,row in data}
        self.s=s={u:{a:rat(b) for a,b in row} for u,j,row in data}
        self.C=C=tuple(range(len(data[0][2])+1))
        require(len(C)>=2 and v in r and len(r)==len(data),'invalid log or query')
        for u,j,row in data:
            require(type(u)==type(j)==int and j in C and all(type(t)==int for t,z in row),'invalid IDs')
            require(len(row)==len(s[u])==len(C)-1 and set(s[u])<set(C),'use named top-(C-1)')
            require(list(s[u])==sorted(s[u],key=lambda t:(-s[u][t],t)),'bad order')
        self.v=v
        self.h=h={u:next(iter(set(C)-s[u].keys())) for u in r}
        self.f=f={u:min(s[u].values()) for u in r}
        self.N=N=tuple(sorted(u for u in r if h[u]==r[u]))
        self.V=V=set(r)-set(N)
        require(N and v in V and len({r[u] for u in N})==1,'need one missing reference class')
        self.i=i=r[N[0]]
        self.j=j=r[v]
        require(j<i and i in s[v],'need a visible rival with lower tie priority than the query reference')
        self.D=D=s[v][i]-s[v][j]
        self.U=U=tuple(sorted(u for u in r if r[u]==i and h[u]==j))
        self.T=T={u for u in r if r[u]==i}-set(U)
        require(all(s[u].get(i,f[u])-s[u][j]<=D for u in T),'unresolved comparison outside U')
        require(all(s[u][i]-D<f[u] for u in U),'U must straddle the threshold')
        # Upper witness with b_j-b_i=D. Contract j to i, adding D to its
        # score. The query tie is won by j. Every other listed win is strict.
        force=[]
        for u in V-T:
            a=r[u]
            for b in C:
                if b==a or (u==v and b==i) or (u in U and b==j):
                    continue
                aa=i if a==j else a
                bb=i if b==j else b
                c=s[u][a]-s[u].get(b,f[u])+D*((a==j)-(b==j))
                force.append((aa,bb,c,u))
        graph(tuple(t for t in C if t!=j),force)
        self.light={}
        # Ranks of all cap arcs. One may only use fully known arcs as
        # lower-bound witnesses. A cap itself is used only for upper bounds.
        for u in V-{v}:
            a=r[u]
            for b in C:
                if b!=a:
                    self.light.setdefault((a,b),[]).append((s[u][a]-s[u].get(b,f[u]),u))
        for seq in self.light.values():
            seq.sort()
        self.cache={}
        self.paths={}
        self.append_order=[]
        self.dist(())
        require(1+len(N)<len(T),'no forced omission proved')
        self.discover()

    def dist(self,excluded):
        key=frozenset(excluded)
        if key not in self.cache:
            arcs=[]
            for (a,b),seq in sorted(self.light.items()):
                e=next((x for x in seq if x[1] not in key),None)
                if e is not None:
                    arcs.append((a,b,*e))
            self.cache[key]=graph(self.C,arcs)
        return self.cache[key]

    def profiles(self):
        # Prefixes of paths in each start class, total < all-left cover.
        paths=self.paths
        starts=sorted(paths)
        cuts={}
        for a in product(*(range(len(paths[t])+1) for t in starts)):
            if sum(a)>=len(self.N):
                continue
            nxt=[(t,paths[t][l][0]) for t,l in zip(starts,a) if l<len(paths[t])]
            cuts[a]=tuple(min(self.f[u],max(self.s[u][t]-w for t,w in nxt)) if nxt else None for u in self.N)
        def exceeds(x,y):
            return x is not None and (y is None or x>y)
        retained=[a for a in cuts if not any(sum(b)<sum(a) and
                    sum(b)+sum(exceeds(x,y) for x,y in zip(cuts[b],cuts[a]))<=sum(a) for b in cuts)]
        self.starts=starts
        self.cuts=cuts
        self.retained=sorted(retained,key=lambda a:(sum(a),a))
        return self.retained

    def violation(self,a):
        deleted=[p[-1] for t,l in zip(self.starts,a) for w,p in self.paths[t][:l]]
        d=self.dist(deleted)
        for u,cut in zip(self.N,self.cuts[a]):
            vals=[(self.s[u][t]-d[t,self.i][0],t) for t in self.C if t!=self.i and (t,self.i) in d]
            if vals:
                high,t=max(vals)
                if cut is None or min(high,self.f[u])>cut:
                    return t,d[t,self.i]
        return None

    def discover(self):
        # First obstruction in a deterministic ordering. No claim of success on
        # every log. Every appended path consumes at least one unused visible row.
        used=set()
        while True:
            for a in self.profiles():
                issue=self.violation(a)
                if issue:
                    t,(weight,path)=issue
                    break
            else:
                return
            require(path and len(set(path))==len(path) and not set(path)&used,
                    'the shortest return overlaps an earlier path')
            ends=[self.r[u] for u in path[1:]]+[self.i]
            require(all(b in self.s[u] for u,b in zip(path,ends)),'return uses an unrecorded comparison')
            require(sum(self.s[u][self.r[u]]-self.s[u][b] for u,b in zip(path,ends))==weight,
                    'incorrect path weight')
            self.paths.setdefault(t,[]).append((weight,path))
            self.paths[t].sort()
            self.append_order.append((t,path))
            used.update(path)

    def ranges(self,revealed):
        # At an unknown left vertex even a strict cap can realize all edges
        # present at the cap. Move down less than the next positive gap.
        for u,x in revealed.items():
            require(u in self.r,'unknown ID')
            scores={**self.s[u],self.h[u]:x}
            require(sorted(scores,key=lambda k:(-scores[k],k))[-1]==self.h[u],'incompatible lookup')
        def size(low):
            edges={}
            for u in self.N:
                edges[u]=[(t,path) for t in self.paths for w,path in self.paths[t]
                          if (low and u not in revealed) or revealed.get(u,self.f[u])<=self.s[u][t]-w]
            return matching(edges)
        kl=1+size(False)
        kh=1+size(True)
        fl=len(self.T)+sum(u in revealed and self.s[u][self.i]-revealed[u]<=self.D for u in self.U)
        fh=fl+sum(u not in revealed for u in self.U)
        return (kl,kh),(fl,fh),(fl-kh,fh-kl)

if __name__=='__main__':
    if len(sys.argv)<3:
        raise SystemExit(__doc__)
    try:
        box=Certificate(json.loads(Path(sys.argv[1]).read_bytes()),int(sys.argv[2]))
        print('N',*box.N,'\nU',*box.U,'\nForced base',len(box.T),'D',box.D)
        print('Discovery order',box.append_order)
        print('Paths by initial class', {t:[p for w,p in box.paths[t]] for t in box.starts})
        print('Covers',len(box.cuts),'retained',len(box.retained))
        print('Profiles',box.retained)
        look={}
        for name in sys.argv[3:]:
            for u,x in json.loads(Path(name).read_bytes()):
                require(u not in look,'duplicate lookup')
                look[u]=rat(x)
        print('Exact integer ranges for k, forced misses and cost',box.ranges(look))
    except Inconclusive as ex:
        raise SystemExit('Inconclusive: '+str(ex))
