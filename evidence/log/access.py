"""Query depth before access, minimum certificates with answers in hand.

python -I -S -B log/access.py log/ordinary.json 431
python -I -S -B log/access.py log/ordinary.json 431 log/nine.json log/thirty.json --budget 100

The general threshold test needs a successful matching certificate. A lookup
reveals the score of one left vertex (its entire neighborhood) or one U bit.
The routines here take no preselected list of important row identifiers.
"""
from pathlib import Path
import argparse
import json
import sys
from itertools import product
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from derive import Certificate, matching, require, rat, Inconclusive

def mincost(edges,free,prepaid=()):
    """Return one cheapest reveal set at each feasible matching size.
    Successive shortest augmenting paths with costs in {-1,0,1}.
    Left and right labels need not be disjoint.
    """
    exempt=set(prepaid)
    charge={(u,v):int(u not in exempt and v not in free[u])
            for u in edges for v in edges[u]}
    left=sorted(edges)
    right=sorted({j for _,j in charge})
    forward={}
    result={0:()}
    while True:
        occupied=set(forward.values())
        dist={(0,u):0 for u in left if u not in forward}
        parent={}
        arcs=[]
        for (u,j),c in sorted(charge.items()):
            a,b=(0,u),(1,j)
            arcs.append((b,a,-c) if forward.get(u)==j else (a,b,c))
        for step in range(len(left)+len(right)):
            changed=False
            for a,b,c in arcs:
                if a in dist and (b not in dist or dist[b]>dist[a]+c):
                    dist[b]=dist[a]+c
                    parent[b]=a
                    changed=True
            if not changed:
                break
        ends=[(dist[1,j],j) for j in right if j not in occupied and (1,j) in dist]
        if not ends:
            break
        delta,j=min(ends)
        node=(1,j)
        while node in parent:
            u=parent[node]
            forward[u[1]]=node[1]
            if u not in parent:
                break
            node=parent[u]
        take=tuple(sorted(u for u,j in forward.items() if charge[u,j]))
        require(len(set(forward.values()))==len(forward),'augmenting path')
        require(len(take)==len(result[len(forward)-1])+delta,'augmentation cost')
        result[len(forward)]=take
    require(len(forward)==matching(edges),'incomplete matching')
    return result

def flexible(edges):
    """Left vertices that some maximum matching omits."""
    r=matching(edges)
    return {u for u in edges if matching({v:adj for v,adj in edges.items() if v!=u})==r}

def cover_rightmost(edges):
    """Union of right sides of minimum covers, using deletion of one vertex.
    A vertex belongs to some minimum cover iff deleting it drops the matching size.
    """
    r=matching(edges)
    return {j for j in set().union(*edges.values())
            if matching({u:adj-{j} for u,adj in edges.items()})<r}

def expandable(cap,levels):
    """Canonical graph of minimum size. Ordered levels are nested neighborhoods."""
    D=cover_rightmost(cap)
    chosen={}
    for u in cap:
        chosen[u]=cap[u]
        if cap[u]<=D:
            for adj in levels[u]:
                if adj<=D:
                    chosen[u]=adj
                else:
                    break
    require(matching(chosen)==matching(cap),'minimum graph')
    return chosen

class Access:
    def __init__(self,cert):
        self.cert=cert
        self.N=cert.N
        self.U=cert.U
        self.base=len(cert.T)-1
        # Label the paths by their starting class and position.
        self.right=tuple((l,i) for l in cert.starts for i in range(len(cert.paths[l])))
        self.top=min(len(self.right),len(self.N))
        self.breaks={}
        self.cap={}
        self.levels={}
        for u in self.N:
            q={(l,i):cert.s[u][l]-cert.paths[l][i][0] for l,i in self.right}
            self.breaks[u]=q
            self.cap[u]={e for e in q if q[e]>=cert.f[u]}
            # At the cap, including an excluded tie, the minimum graph is
            # attainable by moving slightly below the cap. Lower scores
            # introduce one entire tied block of thresholds at a time.
            cur=self.cap[u]
            self.levels[u]=[cur]
            for t in sorted({z for z in q.values() if z<cert.f[u]},reverse=True):
                cur=cur | {e for e in q if q[e]==t}
                self.levels[u].append(cur)
        self.floor=matching(self.cap)
        self.hi=self.base+len(self.U)-self.floor
        self.lo=self.base-self.top
        require((self.lo,self.hi)==cert.ranges({})[2],'endpoints')
    def depth(self):
        """For every nonconstant integer budget. Last means the largest one."""
        m=len(self.U)
        out={'interval':[self.lo,self.hi],'matching':[self.floor,self.top]}
        if self.lo==self.hi:
            return dict(out,exact_value_depth=0)
        if self.floor==self.top:
            return dict(out,all_budget_bounds=[m,m],last_budget=self.hi-1,
                        last_budget_depth=m,exact_value_depth=m)
        minimal=expandable(self.cap,self.levels)
        B=sorted(flexible(minimal))
        lower=len(B)+m
        upper=len(self.N)+m
        out.update(flexible_at_minimum=B,all_budget_bounds=[lower,upper],
                   last_budget=self.hi-1,last_budget_depth=lower,
                   all_budgets_need_every_entry=(lower==upper))
        if lower==upper:
            out['exact_value_depth']=upper
        return out
    def profiles(self):
        # Only a fixed number of path groups for fixed class count.
        for a in product(*(range(len(self.cert.paths[t])+1) for t in self.cert.starts)):
            yield {(l,i) for l,n in zip(self.cert.starts,a) for i in range(n)}

class Realized:
    """Score replies for all entries of N and U. Remaining replies are unnecessary."""
    def __init__(self,access,replies):
        self.a=a=access
        c=a.cert
        require(set(a.N+a.U)<=set(replies),'need answers on N and U')
        self.replies=replies
        self.actual={u:{e for e,t in a.breaks[u].items() if replies[u]<=t} for u in a.N}
        self.value=matching(self.actual)
        self.yes=tuple(u for u in a.U if c.s[u][c.i]-replies[u]<=c.D)
        self.no=tuple(u for u in a.U if c.s[u][c.i]-replies[u]>c.D)
        self.cost=a.base+len(self.yes)-self.value
        require(c.ranges(replies)[2]==(self.cost,self.cost),'actual cost')
        self.up=mincost(self.actual,a.cap)
        # To force matching size <= b, all unread rows must lie on the left
        # side of a cover of size b whenever b is below the possible maximum.
        self.down={a.top:()}
        for P in a.profiles():
            contained=sorted(u for u in a.N if self.actual[u]<=P)
            for b in range(self.value,a.top):
                need=len(a.N)-b+len(P)
                if len(contained)>=need:
                    key=tuple(contained[:need])
                    if b not in self.down or (need,key)<(len(self.down[b]),self.down[b]):
                        self.down[b]=key
        require(len(self.down)==a.top-self.value+1,'upper certificates')
    def remaining(self,ids):
        return self.a.cert.ranges({u:self.replies[u] for u in ids})[2]
    def exact(self):
        B=flexible(self.actual) if self.value<self.a.top else set()
        more=mincost(self.actual,self.a.cap,B)[self.value]
        result=tuple(sorted(B|set(more)|set(self.a.U)))
        require(self.remaining(result)==(self.cost,self.cost),'equality witness')
        return result
    def budget(self,t):
        a=self.a
        options=[]
        if self.cost>t:
            for p in range(len(self.yes)+1):
                b=min(a.top,a.base+p-t-1)
                if b>=self.value:
                    options.append(self.down[b]+self.yes[:p])
        else:
            for g in range(len(self.no)+1):
                b=max(0,a.base+len(a.U)-g-t)
                if b<=self.value:
                    options.append(self.up[b]+self.no[:g])
        result=min(options,key=lambda z:(len(z),-sum(u in a.N for u in z),z))
        l,h=self.remaining(result)
        require((self.cost<=t and h<=t) or (self.cost>t and l>t),'budget witness')
        return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log',type=Path)
    ap.add_argument('query',type=int)
    ap.add_argument('answers',type=Path,nargs='*')
    ap.add_argument('--budget',type=int)
    ns=ap.parse_args()
    a=Access(Certificate(json.loads(ns.log.read_bytes()),ns.query))
    print('Before lookups',json.dumps(a.depth(),sort_keys=True),flush=True)
    if not ns.answers:
        require(ns.budget is None,'minimum realized certificates require replies')
        return
    observed={}
    for p in ns.answers:
        for u,x in json.loads(p.read_bytes()):
            require(type(u)==int and u not in observed,'duplicate or invalid row')
            observed[u]=rat(x)
    instance=Realized(a,observed)
    ids=instance.exact()
    print('Given replies, exact cost',instance.cost,'minimum size',len(ids),'rows',*ids)
    if ns.budget is not None:
        b=instance.budget(ns.budget)
        print('Cost <=',ns.budget,instance.cost<=ns.budget,'minimum size',len(b),
              'remaining',instance.remaining(b),'rows',*b)
if __name__=='__main__':
    try:
        main()
    except Inconclusive as err:
        raise SystemExit('Inconclusive: '+str(err))
