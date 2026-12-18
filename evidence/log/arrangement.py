"""Exact attainable costs for small logs. Python 3.10+, no solver package.

python -I -S -B log/arrangement.py log/construction.json 0

A log is either [ [id, reference, [[class, score], ...]], ... ] with named
top scores, or {"classes": C, "rows": [[id, reference, bounds], ...]}.
Each bound [a,b,op,c] means p[a] - p[b] op c, op '<' or '<='.
p[reference]=0, p[j]=s[reference]-s[j], p[C]=s[reference].
Scores and constants are integers or rational strings. See README for costs.

The sign arrangement is visited lazily. Fourier--Motzkin tests feasibility
over the rationals, retaining equality faces. No floating-point tolerance.
This implementation favors inspection over speed. Use derive.py on the
archived record, for which the shorter matching certificate succeeds.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import gcd,lcm
from pathlib import Path
import argparse,json

def valid(test,msg):
    if not test:
        raise ValueError(msg)

def rat(x):
    valid(type(x) in (int,str),'expected an integer or a rational string')
    return Fraction(x)

def rows(log):
    if isinstance(log,list):
        valid(bool(log) and bool(log[0][2]),'empty record or rank list')
        # Missing classes cannot reliably be inferred from observed names.
        raise ValueError('Specify the class count for a top list using --classes.')
    C=log['classes']
    valid(type(C)==int and C>=2,'invalid class count')
    out={}
    source=log['rows'] if 'rows' in log else log['top']
    valid(bool(source),'empty input')
    for u,i,s in source:
        valid(type(u)==type(i)==int and u not in out and i in range(C),'bad ID or reference')
        bounds=[]
        if 'rows' in log:
            for a,b,op,c in s:
                valid(type(a)==type(b)==int and a in range(C+1) and b in range(C+1)
                      and op in ('<','<='),'invalid bound')
                bounds.append((b,a,rat(c),int(op=='<')))
        else:
            vis={j:rat(val) for j,val in s}
            valid(len(s)==len(vis) and all(type(j)==int and j in range(C) for j in vis),
                  'bad top scores')
            valid(list(vis)==sorted(vis,key=lambda j:(-vis[j],j)),'invalid priority order')
            for j,y in vis.items():
                bounds.extend([(j,C,y,0),(C,j,-y,0)])
            if vis:
                last=next(reversed(vis))
                bounds.extend((h,C,vis[last],int(h<last)) for h in range(C) if h not in vis)
        out[u]=(i,bounds)
    # Rescale constants before using integer sign tests.
    scale=lcm(*(a.denominator for i,rr in out.values() for j,k,a,t in rr))
    return C,{u:(i,[(j,k,int(a*scale),t) for j,k,a,t in rr]) for u,(i,rr) in out.items()}

def add(a,b):
    return tuple(i+j for i,j in zip(a,b))

def neg(a):
    return tuple(-x for x in a)

def sub(a,b):
    return tuple(i-j for i,j in zip(a,b))

def closure(C,reference,bounds,boxed=False):
    # Static expressions (lambda,constant,mu) denote lambda/e + constant + mu*e.
    # These weak constraints include a subtraction of e for each strict edge.
    Z=(0,0,0)
    d=[[Z if i==j else None for j in range(C+1)] for i in range(C+1)]
    def tighten(i,j,v):
        if d[i][j] is None or v<d[i][j]:
            d[i][j]=v
    for i,j,y,t in bounds:
        tighten(i,j,(0,y,-t))
    if boxed:
        for j in range(C+1):
            tighten(reference,j,(1,0,0))
            tighten(j,reference,(1,0,0))
    for k in range(C+1):
        for i in range(C+1):
            if d[i][k] is not None:
                for j in range(C+1):
                    if d[k][j] is not None:
                        tighten(i,j,add(d[i][k],d[k][j]))
        valid(all(d[i][i]>=Z for i in range(C+1)),'infeasible row')
    return d

def fixed(d,i,j):
    a,b=d[i][j],d[j][i]
    if a is not None and b is not None and a[1]+b[1]==0:
        return a[1]
    return None

# Exact feasibility of linear comparisons. Each inequality (a,s) means
# sum(a[k]*x[k])+a[-1] >= 0, strictly when s is true.
def primitive(a):
    g=gcd(*a)
    return tuple(x//g for x in a) if g>1 else a

def reduce_system(conditions):
    out={}
    for a,s in conditions:
        if not any(a[:-1]):
            if a[-1]<0 or (s and a[-1]==0):
                return None
            continue
        a=primitive(a)
        if neg(a) in out and (s or out[neg(a)]):
            return None
        out[a]=out.get(a,False) or s
    return frozenset(out.items())

@lru_cache(maxsize=20000)
def feasible(S):
    if S is None:
        return False
    if not S:
        return True
    dim=len(next(iter(S))[0])-1
    # First eliminate an explicit equality if present, otherwise use the
    # coordinate with the fewest positive-negative pairs.
    def priority(k):
        pos=sum(a[k]>0 for a,s in S)
        negs=sum(a[k]<0 for a,s in S)
        return pos*negs,-(pos+negs),k
    equal=next((a for a,s in sorted(S) if not s and (neg(a),False) in S),None)
    k=(next(j for j,t in enumerate(equal[:-1]) if t) if equal else min(range(dim),key=priority))
    pos,minus,other=[],[],[]
    for a,s in S:
        b=a[:k]+a[k+1:]
        if a[k]==0:
            other.append((b,s))
        elif a[k]>0:
            pos.append((a[k],b,s))
        else:
            minus.append((-a[k],b,s))
    if equal:
        # Pair each inequality only with the opposing half of this equality.
        eq=(equal if equal[k]>0 else neg(equal))
        q=eq[:k]+eq[k+1:]
        pairs=[(z,(eq[k],neg(q),False)) for z in pos]+[((eq[k],q,False),z) for z in minus]
    else:
        pairs=product(pos,minus)
    for (p,a,s),(q,b,t) in pairs:
        other.append((tuple(q*x+p*y for x,y in zip(a,b)),s or t))
    return feasible(reduce_system(other))

class Split(Exception):
    pass

def signum(t):
    return (t>0)-(t<0)

class Face:
    # Dynamic expressions are (lambda, affine coefficients, constant, mu).
    def __init__(self,S,known):
        self.S=S
        self.known=known

    def sign(self,a):
        if a[0]:
            return signum(a[0])
        h=a[1:-1]
        if not any(h[:-1]):
            return signum(h[-1]) or signum(a[-1])
        h=primitive(h)
        direction=signum(next(z for z in h if z))
        if direction<0:
            h=neg(h)
        if h not in self.known:
            pieces=[]
            for r in (-1,0,1):
                extra=([(h,False),(neg(h),False)] if r==0 else
                       [(h if r>0 else neg(h),True)])
                S=reduce_system(list(self.S)+extra)
                if feasible(S):
                    pieces.append((S,r))
            if len(pieces)>1:
                raise Split([(S,{**self.known,h:r}) for S,r in pieces])
            if len(pieces)!=1:
                raise ArithmeticError('lost feasible face')
            self.known[h]=pieces[0][1]
        return direction*self.known[h] or signum(a[-1])

    def maximum(self,items):
        best=items[0]
        for y in items[1:]:
            if self.sign(sub(y,best))>0:
                best=y
        return best

def insert(d,i,j,w,face):
    # Strict comparison y[j]-y[i]<w. A nonpositive cycle is forbidden.
    if d[i][j] is not None and face.sign(sub(w,d[i][j]))>=0:
        return d
    if d[j][i] is not None and face.sign(add(d[j][i],w))<=0:
        return None
    out=[row.copy() for row in d]
    for a in range(len(d)):
        if d[a][i] is not None:
            via=add(d[a][i],w)
            for b in range(len(d)):
                if d[j][b] is not None:
                    t=add(via,d[j][b])
                    if d[a][b] is None or face.sign(sub(t,d[a][b]))<0:
                        out[a][b]=t
    return out

def competitor(C,T,need,face,zero):
    # An optimal competitor can be chosen off every comparison hyperplane.
    # Split by the first failed comparison, or by winning the entire row.
    d=[[zero if j==i else None for j in range(C)] for i in range(C)]
    for i,j,m in need:
        d=insert(d,i,j,m,face)
        if d is None:
            raise ArithmeticError('infeasible query')
    frontier=[(d,0)]
    for edges in T:
        after=[]
        for D,n in frontier:
            for i,j,m in edges:
                bad=insert(D,j,i,neg(m),face)
                if bad is not None:
                    after.append((bad,n))
                D=insert(D,i,j,m,face)
                if D is None:
                    break
            else:
                after.append((D,n+1))
        frontier=after
    return max(count for d,count in frontier)


class Solver:
    def __init__(self,log,v,classes=None):
        if isinstance(log,list) and classes is not None:
            log={'classes':classes,'top':log}
        C,systems=rows(log)
        self.C=C
        valid(v in systems,'missing query ID')
        full={u:closure(C,*row) for u,row in systems.items()}
        self.i=i=systems[v][0]
        d=full[v]
        self.data=[]
        weights={(a,b):set() for a in range(C) for b in range(C) if a!=b}
        for u,(r,bs) in systems.items():
            if u!=v:
                self.data.append((r,closure(C,r,bs,True)))
                for j in range(C):
                    if j==r:
                        continue
                    y=fixed(full[u],r,j)
                    if y is not None:
                        weights[r,j].add(y)
        # Eliminate z by the closure on margin coordinates.
        fixed_v=[fixed(d,i,j) for j in range(C)]
        free=[j for j in range(C) if fixed_v[j] is None]
        dim=C-1+len(free)
        self.zero=Z=(0,)*(dim+3)
        self.eps=Z[:-1]+(1,)
        def variable(t):
            return Z[:t+1]+(1,)+Z[t+2:]
        self.x=[Z]+[variable(j-1) for j in range(1,C)]
        self.q=q=[variable(C-1+free.index(j)) if j in free else self.lift((0,fixed_v[j],0))
                  for j in range(C)]
        constraints=[]
        for a,b in product(range(C),repeat=2):
            if d[a][b] is not None:
                val=sub(self.lift(d[a][b]),sub(q[b],q[a]))
                constraints.append((val[1:-1],val[-1]<0))
        self.domain=reduce_system(constraints)
        valid(feasible(self.domain),'empty query projection')
        self.need=[(i,j,q[j]) for j in range(C) if j!=i]
        # Repeated equal tests are immaterial. Simple paths use each source
        # class at most once and therefore cannot reuse a row.
        self.tests=[]
        for start in free:
            cuts=set()
            def visit(t,seen,dist):
                if t==i:
                    cuts.add(dist)
                    return
                for b in range(C):
                    if b not in seen:
                        for w in weights[t,b]:
                            visit(b,seen|{b},dist+w)
            visit(start,{start},0)
            self.tests.extend(add(q[start],self.lift((0,w,0))) for w in sorted(cuts))
        self.data=[(r,[[self.lift(y) for y in line] for line in d]) for r,d in self.data]

    def lift(self,t):
        return (t[0],)+self.zero[1:-2]+t[1:]

    def canonical(self,face):
        # D[a][b] bounds p_b - p_a. Extra win constraints all point to r.
        # With no negative cycle, a shortest path to r uses at most one new edge.
        T=[]
        hits=0
        C=self.C
        for r,d in self.data:
            req=[(j,add(sub(self.x[j],self.x[r]),self.eps)) for j in range(C) if j!=r]
            ok=all(face.sign(sub(d[r][j],w))>=0 for j,w in req)
            hits+=int(ok)
            edges=[]
            for a in range(C):
                if a==r:
                    continue
                candidates=[neg(d[a][r])]
                if ok:
                    candidates.extend(sub(w,d[a][j]) for j,w in req)
                edges.append((r,a,face.maximum(candidates)))
            T.append(edges)
        return hits,T

    def evaluate(self,face):
        key=tuple(face.sign(z)>0 for z in self.tests)
        x_wins=all(face.sign(sub(m,sub(self.x[j],self.x[i])))>0 for i,j,m in self.need)
        count,T=self.canonical(face)
        # Max f(x)-V_Y for x arbitrary. Max f(x)-V_X for x winning v.
        upper=count-competitor(self.C,T,self.need,face,self.zero)
        reverse=count-competitor(self.C,T,[],face,self.zero) if x_wins else None
        return key,upper,reverse

    def solve(self):
        todo=[(self.domain,{})]
        out={}
        while todo:
            cell=Face(*todo.pop())
            try:
                key,h,d=self.evaluate(cell)
            except Split as branch:
                todo.extend(branch.args[0])
                continue
            h0,d0=out.get(key,(None,None))
            out[key]=(h if h0 is None else max(h0,h),
                      d if d0 is None else d0 if d is None else max(d,d0))
        result=set()
        for h,d in out.values():
            if d is None or -d>h:
                raise ArithmeticError('inconsistent endpoints')
            result.update(range(max(0,-d-1),max(0,h-1)+1))
        return sorted(result)

def solve(log,query,classes=None):
    return Solver(log,query,classes).solve()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Exact face enumeration for small score logs.')
    parser.add_argument('input',type=Path)
    parser.add_argument('query',type=int)
    parser.add_argument('--classes',type=int)
    args=parser.parse_args()
    print(json.dumps(solve(json.loads(args.input.read_bytes()),args.query,args.classes)))
