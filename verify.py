'''Deterministic unit checks cross-verifying the real-score, finite-grid,
feedback-arc-set hardness, and synthetic matching constructions offline.'''
import runpy, json
from pathlib import Path
from itertools import product
base=Path(__file__).resolve().parent
g=runpy.run_path(str(base/'grid.py'))

def check(c,d,rows,expected):
    # Independent oracle: enumerate completed tables and subsets of agreement
    # constraints. Minimum cycle weight on every simple cycle must be positive.
    def feasible(selected):
        a=[[0 if i==j else 10**6 for j in range(c)] for i in range(c)]
        for r,s in selected:
            for j in range(c):
                if j!=r:
                    a[r][j]=min(a[r][j],c*(s[r]-s[j])-1)
        for k in range(c):
            for i in range(c):
                for j in range(c):
                    a[i][j]=min(a[i][j],a[i][k]+a[k][j])
        return all(a[i][i]>=0 for i in range(c))
    choices=[[(r,s) for s in product(range(d),repeat=c)
              if sorted(enumerate(s),key=lambda p:(-p[1],p[0]))[:len(t)]==t]
             for r,t in rows]
    out=set()
    for S in product(*choices):
        counts=[(len(w),mask&1) for mask in range(1<<len(S))
                if feasible(w:=[s for j,s in enumerate(S) if (mask>>j)&1])]
        out.add(max(i for i,b in counts)-max(i for i,b in counts if b))
    assert sorted(out)==expected==g['solve'](c,d,rows),(out,expected)
    print('grid, exact cycle oracle agrees',c,d,len(rows),expected)
for c,d,n,y in [(3,1,2,[0]),(3,2,4,[0,2]),(3,3,6,[0,2,4]),(3,3,7,[0,2,5]),(4,2,4,[0,2])]:
    check(c,d,g['tight'](c,d,n),y)
check(3,2,[(0,[(1,1),(0,0)]),(1,[(0,1),(2,1)]),(0,[(1,1),(0,0)])],[0])
# Joint attainment of both minima, including a positive singleton.
check(3,1,[(0,[(0,0),(1,0)])]+[(1,[(0,0),(1,0)])]*2,[1])
check(3,2,[(0,[(0,1),(1,1)])]+[(1,[(0,0),(1,0)])]*2+[(2,[(0,1),(2,1)])]*2,[1,3])
import subprocess,sys
def exact(path):
    return json.loads(subprocess.check_output([sys.executable,'-I','-S','-B',str(base/'evidence/log/arrangement.py'),str(path),'0']))
assert exact(base/'five.json')==[1,3]
assert exact(base/'evidence/log/construction.json')==[1,3]
print('Real-score log checks: both [1, 3].')
b_mod=runpy.run_path(str(base/'benchmark_suite.py'))
b_res=b_mod['run_benchmark_suite']()
print('FAS reduction & synthetic benchmark checks passed:',len(b_res['fas_checks']),len(b_res['families']))
