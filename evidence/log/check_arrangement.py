"""Software checks on the constructions in the article. No trained model or measured performance."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arrangement import solve,feasible,reduce_system

if not __debug__:
    raise RuntimeError('Assertions required')

def bounds(log):
    C=log['classes']
    out=[]
    for u,i,pairs in log['top']:
        seen=dict(pairs)
        last=pairs[-1][0]
        cs=[]
        for a,t in pairs:
            cs.extend([[C,a,'<=',t],[a,C,'<=',str(-F(t))]])
        for a in range(C):
            if a not in seen:
                cs.append([C,a,'<' if a<last else '<=',seen[last]])
        out.append([u,i,cs])
    return {'classes':C,'rows':out}

def check():
    doc=json.loads(Path(__file__).with_name('construction.json').read_bytes())
    assert solve(doc,0)==[1,3]
    # Representation equivalence and both sides of the query threshold.
    row=bounds(doc)
    assert solve(row,0)==[1,3]
    for op,term,expect in [('<',-1,[1]),('<=',-1,[1,3])]:
        row=bounds(doc)
        row['rows'][0][2].append([3,0,op,term])  # s0=-a, s0 < -1 or s0 <= -1
        assert solve(row,0)==expect
    for x,expect in [(1,[3]),(F(10**32+1,10**32),[1])]:
        row=bounds(doc)
        row['rows'][0][2].extend([[3,0,'<=',str(-x)],[0,3,'<=',str(x)]])
        assert solve(row,0)==expect
    print('PASS seven-row top-two, row bounds, open and closed faces, a=1 and 1+10^-32',flush=True)
    # Coincident paths of Section III with a missing reference at the query.
    double={'classes':3,'top':[[0,0,[[1,0],[2,-1]]],[1,1,[[1,2],[0,0]]],[2,1,[[1,2],[0,0]]]]}
    assert solve(double['top'],0,3)==[0,1]
    eq=bounds(double)
    eq['rows'][0][2].extend([[3,0,'<=',-2],[0,3,'<=',2]])
    assert solve(eq,0)==[1]
    print('PASS coincident returns, missing reference and its tie',flush=True)
    # Two-class width example in Supplementary Section V, query fixed.
    binary={'classes':2,'top':[[0,0,[[1,0],[0,-10]]],[1,1,[[1,0],[0,'-1/2']]],
                                 [2,1,[[1,0],[0,'-1/2']]],[3,1,[[1,0]]],[4,1,[[1,0]]]]}
    assert solve(binary,0)==[1,2,3]
    for x in (0,1,2):
        complete=json.loads(json.dumps(binary))
        for j in range(2):
            complete['top'][3+j][2].append([0,-4 if j<x else -12])
        assert solve(complete,0)==[x+1]
    # A permitted priority tie for the lowest score, then an impossible tie.
    weak={'classes':2,'rows':[[0,0,[[1,0,'<=',0],[0,1,'<=',0]]]]}
    assert solve(weak,0)==[0]
    weak['rows'][0][2][0][2]='<'
    try:
        solve(weak,0)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted an empty row')
    # No artificial lower bound on a hidden score. The rows are completely free.
    assert solve({'classes':2,'rows':[[0,0,[]],[1,1,[]]]},0)==[0]
    # Common slack on a coupled equality face.
    plane=[((1,1,0),False),((-1,-1,0),False),((1,0,0),True)]
    assert feasible(reduce_system(plane))
    assert not feasible(reduce_system(plane+[((0,1,0),False)]))
    print('PASS fixed query, binary width, complete tables, strict cycles, unbounded rows, projection')

if __name__=='__main__':
    check()
