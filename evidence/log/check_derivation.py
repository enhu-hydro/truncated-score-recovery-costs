"""Cross-check the discovered certificate. Software tests, no new model observations."""
from pathlib import Path
from fractions import Fraction as F
import json
from derive import Certificate,Inconclusive
import matching as m
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
here=Path(__file__).resolve().parent
plain=json.loads((here/'ordinary.json').read_bytes())
cert=Certificate(plain,431)
assert cert.i==2 and cert.j==1 and cert.D==m.D
assert list(cert.N)==m.N and list(cert.U)==m.U
assert cert.paths=={1:list(zip(m.L1,m.P1)),4:list(zip(m.L4,m.P4))}
assert cert.cuts==m.profiles and sorted(cert.retained)==m.core
assert all(cert.violation(key) is None for key in cert.retained)
assert cert.ranges({})==((2,10),(89,119),(79,117))
# Log row order has no semantic role. Check this also under integer translation.
shifted=[[u,r,[[j,str(F(y)+u)] for j,y in t]] for u,r,t in reversed(plain)]
alt=Certificate(shifted,431)
assert alt.paths==cert.paths and alt.retained==cert.retained
inputs=[[],[here/'nine.json'],[here/'nine.json',here/'thirty.json']]
inputs.extend([name] for name in (here/'examples').glob('*.json'))
for args in inputs:
    fixed=m.read_part(args)
    assert cert.ranges(fixed)==m.interval(fixed)==alt.ranges({u:y+u for u,y in fixed.items()})
for x in cert.U:
    t=m.s[x][2]-m.D
    assert cert.ranges({x:t})[2]==(80,117)
    assert cert.ranges({x:t-m.eps})[2]==(79,116)
def reject(fn):
    try:
        fn()
    except Inconclusive:
        return
    raise AssertionError("expected inconclusive")
reject(lambda:Certificate(plain+plain[:1],431))
reject(lambda:Certificate(plain,-1))
reject(lambda:cert.ranges({431:m.cap[431]+1}))
reject(lambda:cert.ranges({-1:F(1)}))
u,i,rank=plain[0]
reject(lambda:Certificate([[u,i,rank[::-1]]]+plain[1:],431))
reject(lambda:Certificate([[u,i,rank[:-1]]]+plain[1:],431))
print('PASS discovered paths, thresholds, profiles, transcripts, ties, invariances and invalid inputs.')
