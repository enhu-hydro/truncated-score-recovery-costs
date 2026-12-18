"""Check the no-repeat constructions by exact subset projection, with no grid of sampled a."""
from fractions import Fraction as F
from itertools import combinations
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

def eight():
    # The blank on the query (first row) means -a. On other rows it is an arbitrary last score.
    return [(1,[None,0,3,-1,-2]),(2,[-3,-1,0,-11,None]),
            (0,[0,F(-1,8),-4,-12,None]),(0,[0,-3,F(1,4),-13,None]),
            (2,[F(-1,2),-14,0,-10,None]),(0,[0,4,-2,None,-1]),
            (0,[0,-5,-15,F(15,4),None]),(3,[-6,F(1,4),-10,0,None])]

def sharp(C):
    delta=[None]+[F(j-1,2*C) for j in range(1,C)]
    rows=[(0,delta)]
    def hide(i,t):
        k=min(range(1,C),key=lambda j:t[j])
        assert k!=i
        t[k]=None
        return (i,t)
    for j in range(1,C):
        row=[-2-delta[j]]+[-4-delta[h] for h in range(1,C)]
        row[j]=0
        rows.append(hide(j,row))
    for z in (1,2):
        rows.append(hide(1,[z,0]+[-4-2*z-delta[h] for h in range(2,C)]))
    return rows

def projected(table,subset,usecap):
    # Projection on the query parameter, via all simple returns in the other rows.
    ri,sq=table[0]
    c=range(len(sq))
    d=[[F(0) if i==j else None for j in c] for i in c]
    def offer(i,j,value):
        if d[i][j] is None or d[i][j]>value:
            d[i][j]=value
    edges=[]
    for index in subset:
        i,row=table[index]
        for j,t in enumerate(row):
            if j==i or (t is None and not usecap):
                continue
            if t is None:
                t=min(x for x in row if x is not None)
            w=row[i]-t
            edges.append((i,j,w))
            offer(i,j,w)
    for k in c:
        for i in c:
            for j in c:
                if d[i][k] is not None and d[k][j] is not None:
                    offer(i,j,d[i][k]+d[k][j])
    if any(d[j][i] is not None and w+d[j][i]<=0 for i,j,w in edges):
        return False,None
    lo=-min(x for x in sq if x is not None)
    hi=None
    for j in c:
        if j==ri or d[j][ri] is None:
            continue
        if ri==0:
            h=d[j][ri]-sq[j]
            hi=h if hi is None else min(hi,h)
        elif j==0:
            lo=max(lo,-sq[ri]-d[j][ri])
        elif sq[ri]-sq[j]+d[j][ri]<=0:
            return True,None
    return True,((lo,hi) if hi is None or lo<hi else None)

def prove(table,breakpoint,expected):
    n=len(table)
    seen=set()
    for i,row in table:
        t=[x for x in row if x is not None]
        assert len(set(t))==len(t)==len(row)-1
        if row[i] is None:
            continue
        for j,x in enumerate(row):
            if x is not None and j!=i:
                key=(i,j,row[i]-x)
                assert key not in seen
                seen.add(key)
    lower=-min(x for x in table[0][1] if x is not None)
    assert projected(table,tuple(range(1,n)),True)[0] # k<=1, even at all caps
    def forced_envelope(usecap):
        answer={}
        for size in range(n):
            for X in combinations(range(1,n),size):
                valid,I=projected(table,X,usecap)
                if valid and I:
                    answer[I]=max(answer.get(I,0),size+1)
        return answer
    easy=forced_envelope(False)
    hard=forced_envelope(True)
    # Include every endpoint and each intervening open cell, plus the unbounded ray.
    cuts=sorted({t for I in list(easy)+list(hard) for t in I if t is not None}|{lower}|set(breakpoint if isinstance(breakpoint,list) else [breakpoint]))
    representatives=cuts[1:]+[F(a+b,2) for a,b in zip(cuts,cuts[1:])]+[cuts[-1]+1]
    prices=set()
    for a in representatives:
        v=[]
        for envelope in [easy,hard]:
            best=max(count for (l,h),count in envelope.items() if l<a and (h is None or a<h))
            assert best<n-1 # every optimum excludes the query
            v.append(n-1-best)
        assert v[0]==v[1]==expected(a)
        prices.add(v[0])
    print("PASS",len(table[0][1]),"classes",n,"rows, no repeated known margin per class pair. Costs",sorted(prices))
def stable(C,A):
    """Supplement I. Single omitted rival, strict visible order and no repeated fixed margins.
    A is an ascending list of positive integers. Returns the log, all breakpoints and L(a).
    """
    m=len(A)-1
    jump=[x-y for x,y in zip(A[::-1],A[-2::-1])]
    assert C>=3 and A and A[0]>0 and all(1<=d<=C-2 for d in jump)
    p=A[0]
    # The priority rule excludes the cutoff itself for the hidden class 0.
    rows=[(1,[None,0,4 if m else -2]+[-1-F(k-2,C) for k in range(3,C)])]
    def add(i,d):
        assert d[i]==0 and len(d)<C
        for j in reversed(range(C)):
            if len(d)==C-1:break
            if j not in d:d[j]=-11-C*len(rows)-j
        rows.append((i,[d.get(j) for j in range(C)]))
    if not m:
        for k in range(p+1):
            add(2,{2:0,1:2+F(k+1,p+2)})
        add(2,{2:0,0:F(1,2)})
        add(0,{0:0,2:F(-3,2)})
        for h in range(3,C):add(0,{0:0,h:2})
    else:
        for k in range(p):
            add(2,{2:0,1:-1+F(k+1,2*(p+1))})
        add(0,{0:0,1:F(-1,8)})
        add(0,{0:0,2:F(1,4)})
        add(2,{2:0,0:F(-1,2)})
    w=[F(j+1,m+1) for j in range(m)]
    thresholds=[2+x for x in w]
    for t in thresholds:add(0,{0:0,1:t})
    for h in range(3,C) if m else ():
        active=[j for j in range(m) if jump[j]>=h-1]
        if not active:add(0,{0:0,h:2})
        for r,j in enumerate(active):
            c=2-F(len(active)-r-1,(m+1)**2)
            add(0,{0:0,h:c})
            add(h,{h:0,1:w[j],0:-3-w[j]})
    return rows,thresholds,lambda a:p+sum(d for d,t in zip(jump,thresholds) if a<=t)

def check_stable(C,A):
    table,cuts,f=stable(C,A)
    # Prove independence at all optimal offsets in this instance using known inequalities.
    cl=range(C)
    d=[[F(0) if i==j else None for j in cl] for i in cl]
    for i,row in table[1:]:
        for j,x in enumerate(row):
            if x is not None:
                z=row[i]-x
                if d[i][j] is None or d[i][j]>z:d[i][j]=z
    for k in cl:
        for i in cl:
            for j in cl:
                if d[i][k] is not None and d[k][j] is not None:
                    z=d[i][k]+d[k][j]
                    if d[i][j] is None or d[i][j]>z:d[i][j]=z
    for i,row in table[1:]+[(2,table[0][1])]:
        cap=min(v for v in row if v is not None)
        for j,z in enumerate(row):
            if z is None or (row is table[0][1] and j!=2):
                assert d[i][j] is not None and d[i][j]<row[i]-(cap if z is None else z)
    prove(table,cuts,f)

if __name__=="__main__":
    prove(eight(),4,lambda a:3 if a<=4 else 1)
    prove(sharp(5),2,lambda a:1 if a<2 else 5)
    for C,A in [(3,[2]),(3,[1,2,3]),(4,[1,3]),(4,[1,3,5]),(5,[1,4])]:
        check_stable(C,A)
