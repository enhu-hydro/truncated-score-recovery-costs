"""Reconstruct the released inputs from the round-trip score CSV. Post-verification stage only."""
from hashlib import sha256
from fractions import Fraction as F
from pathlib import Path
import csv,io,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matching import N,U,interval,D,missing,s,ref
if not __debug__:
    raise RuntimeError("Run without -O.")
here=Path(__file__).resolve().parent
raw=(here.parent/'offsets'/'records.csv').read_bytes()
assert sha256(raw).hexdigest()=="ca300193c1c35f830387244aef229077fa227664ed184fe7e64063655049c0af"
src={}
tags={}
for e in csv.DictReader(io.StringIO(raw.decode("ascii"))):
    if e['condition']!='Q-Amazon-s5':
        continue
    u=int(e['node_id'])
    assert u not in src
    tags[u]=int(e['probe_class'])
    src[u]={i:F.from_float(float(e['s'+str(i)])) for i in range(5)}
assert tags==ref
plain=[]
replies={'nine':[],'thirty':[]}
for u,t in sorted(src.items()):
    a=sorted(t,key=lambda j:(-t[j],j))
    assert a[-1]==missing[u]
    plain.append([u,tags[u],[[j,str(t[j])] for j in a[:4]]])
    if u in N or u in U:
        replies['nine' if u in N else 'thirty'].append([u,str(t[a[-1]])])
def enc(obj):
    return json.dumps(obj,separators=(',',':'))
files={'ordinary':'[\n'+',\n'.join(map(enc,plain))+'\n]\n'}
files.update({k:enc(v)+'\n' for k,v in replies.items()})
for tag,line in files.items():
    b=line.encode('ascii')
    filename=tag+'.json'
    assert b==(here/filename).read_bytes()
    print(filename,len(json.loads(b)),sha256(b).hexdigest())
    if len(sys.argv)>1:
        dest=Path(sys.argv[1])
        dest.mkdir(exist_ok=True,parents=True)
        f=dest/filename
        if not f.exists():
            with f.open('xb') as stream:
                stream.write(b)
        assert f.read_bytes()==b
print("PASS 512 IDs, references and source scores, 2048 visible scores, 9 and 30 lookups.")
old=json.loads((here.parent/'identification'/'observed'/'top4.json').read_bytes())
kept=dict(old['kept'])
assert len(kept)==38 and old['budget']==2 and dict(old['ref'])==ref
assert all(src[u]=={j:F(t) for j,t in enumerate(row)} for u,row in kept.items())
assert set(kept)&set(N)=={15916,18115,19131}
assert set(kept)&set(U)=={3696,7576}
seen={u:F(row[missing[u]]) for u,row in kept.items()}
assert all(s[u][2]-seen[u]<=D for u in (3696,7576))
assert interval(seen)==((2,8),(91,119),(83,117))
print('Same 38 positions exogenously given, no prefix information: k=(2,8), k_v=(91,119), L=(83,117).')
print('The prefix-aware calculation is separate. See identification/verify.py.')
