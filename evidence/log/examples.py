"""Create or verify exact partial transcripts. Run in the code folder with all archives of reveals."""
from pathlib import Path
from fractions import Fraction as F
from matching import U,N,read_part,cap,D,s,eps,interval,adjacency
import sys,json
if not __debug__:
    raise RuntimeError("Run with assertions")
root=Path(__file__).parent
actual=read_part([root/'nine.json',root/'thirty.json'])
assert adjacency(actual)=={u:((0,) if u==19131 else ()) for u in N}
conflicts=[u for u in U if s[u][2]-actual[u]<=D]
assert len(conflicts)==25
support=N[:-1]+conflicts[:14]
assert 19131 not in support
a22={u:actual[u] for u in support}
a38={u:actual[u] for u in N[:-1]+U}
w39={u:cap[u]-(F(1,16) if u==1354 else eps) for u in N}
w39.update({u:s[u][2]-D+(eps if j<13 or j==29 else -eps) for j,u in enumerate(U)})
cases=[
    ('actual_22',a22,(101,117)),
    ('actual_38',a38,(112,112)),
    ('constructed_38_missing_U',{u:t for u,t in w39.items() if u!=U[-1]},(100,101)),
    ('constructed_38_missing_N',{u:t for u,t in w39.items() if u!=19131},(100,101)),
    ('constructed_39',w39,(101,101))]
if __name__=='__main__':
    out=root/'examples'
    create='--write' in sys.argv
    if create:
        out.mkdir(exist_ok=True)
    for name,vals,expect in cases:
        fn=out/(name+'.json')
        b=(json.dumps([[u,str(t)] for u,t in vals.items()],separators=(',',':'))+'\n').encode('ascii')
        if create and not fn.exists():
            fn.write_bytes(b)
        assert fn.read_bytes()==b
        observed=read_part([fn])
        assert observed==vals
        k,v,L=interval(observed)
        assert L==expect
        print(name,'k',k,'k_431',v,'L',L)
    # The upper extremal reply is made conditional on the order of U.
    # Check all choices of the last unrevealed node under that rule.
    for u in N+U:
        left={v:t for v,t in actual.items() if v!=u}
        assert (interval(left)[2]==(112,112))==(u==19131)
        right={v:t for v,t in w39.items() if v!=u}
        if u in U and s[u][2]-w39[u]>D:
            right[U[-1]]=s[U[-1]][2]-D-eps
        assert interval(right)[2]==(100,101)
    print("PASS all choices of the final withheld cell.")
