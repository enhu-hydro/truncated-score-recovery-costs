"""Answer a single requirement from a self-contained partial log.

Only the 'pack' command reads an untruncated score file. The other two
commands read just the named JSON log and local source modules.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def local(path):
    name = "_offset_" + path.stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]

ed = local(HERE / "endpoints.py")
solver = local(ROOT / "offsets" / "derive.py")

def freeze(data, budget, ranks):
    """A planned error cap. No need to know the optimum before logging."""
    s = {u:row for u,(r,row) in data.items()}
    r = {u:i for u,(i,row) in data.items()}
    return ed.compress(s, r, budget, ranks)

def encode(log):
    x = dict(classes=log.C, budget=log.k, ranks=log.ranks,
             ref=sorted(log.reference.items()),
             prefix=[[i,j,list(log.prefix[i,j])] for i,j in sorted(log.prefix)],
             kept=[[u,list(map(str,log.kept[u]))] for u in sorted(log.kept)],
             visible=[[u,[[j,str(x)] for j,x in log.visible[u].items()]]
                      for u in sorted(log.visible)])
    return (json.dumps(x, separators=(",",":"))+"\n").encode("ascii")

def decode(blob):
    x = json.loads(blob)
    c,k,m = x["classes"],x["budget"],x["ranks"]
    ids = {u:r for u,r in x["ref"]}
    prefix = {(i,j):tuple(p) for i,j,p in x["prefix"]}
    kept = {u:tuple(map(F,v)) for u,v in x["kept"]}
    vis = {u:{j:F(v) for j,v in row} for u,row in x["visible"]}
    if (not ids or len(ids)!=len(x["ref"]) or not 0<=m<=c or c<2 or k<0
        or set(kept)&set(vis) or set(kept)|set(vis)!=set(ids)
        or any(type(u)!=int or type(r)!=int or not 0<=r<c for u,r in ids.items())
        or any(len(row)!=c for row in kept.values())
        or any(len(row)!=m for row in vis.values())
        or len(vis)!=len(x["visible"]) or len(kept)!=len(x["kept"])
        or len(prefix)!=len(x["prefix"])
        or any(len(row)!=m for u,row in x["visible"])):
        raise ValueError("Malformed or overlapping row groups")
    return ed.Log(c,k,m,ids,prefix,kept,vis)

def with_ref(log, s):
    return {u:(log.reference[u],row) for u,row in s.items()}

def setup(log):
    # Construction also checks both completions against the input log.
    hard,easy = ed.endpoints(log)
    core = with_ref(log,log.kept)
    if not core:
        raise ValueError("Empty retained set")
    result = solver.solve(core,log.k)
    if result is None:
        raise ValueError("Observed optimum exceeds log budget. Need a deeper prefix.")
    return result, core, with_ref(log,hard), with_ref(log,easy)

def prices(log, v, residual):
    """Exact endpoints, or an explicit failure if the residual cap is too low."""
    if v not in log.reference or residual<0:
        raise ValueError("Invalid row or residual cap")
    (k,missed,_),core,hard,easy = setup(log)
    if v not in missed:
        return k,0,0
    # If another optimum matches this row, the constrained price is zero too.
    values = []
    for data in (easy,hard):
        blocked, answer = solver.condition_on(data,v,residual)
        if answer is None:
            raise ValueError("Residual search cap reached. No exact endpoint returned.")
        err,_,_ = answer
        values.append(err-k)
    if not 0<=values[0]<=values[1]:
        raise ArithmeticError("Inconsistent endpoints")
    return k,*values

def affordable(log, v, t):
    """Only use the prefix when the specified threshold is covered."""
    if v not in log.reference or t<0:
        raise ValueError("Invalid row or allowance")
    (k,missed,_),core,_,_ = setup(log)
    if v not in missed:
        return k,True
    if k+t>log.k:
        raise ValueError("Need a deeper prefix for this test, or use 'price'.")
    # Pair conflicts can be removed first. The budget counts all misses.
    i,s = core[v]
    block = {u for u,(j,y) in core.items()
             if i!=j and s[i]-s[j]+y[j]-y[i]<=0}
    room = k+t-len(block)
    if room<0:
        return k,False
    remain = {u:x for u,x in core.items() if u not in block}
    return k, solver.solve(remain,room,required=[v]) is not None

def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(required=True,dest="op")
    pack = subs.add_parser("pack")
    pack.add_argument("condition")
    pack.add_argument("file",type=Path)
    pack.add_argument("--table",type=Path,default=ROOT/"offsets"/"records.csv")
    pack.add_argument("--budget",type=int,required=True)
    pack.add_argument("--top",type=int,default=0)
    for command in ("price","threshold"):
        sp = subs.add_parser(command)
        sp.add_argument("file",type=Path)
        sp.add_argument("row",type=int)
        if command=="price":
            sp.add_argument("--residual",type=int,default=2)
        else:
            sp.add_argument("allowance",type=int)
    return ap.parse_args()

def run():
    args = parse()
    if args.op=="pack":
        data = solver.inputs(args.table)[args.condition]
        log = freeze(data,args.budget,args.top)
        with args.file.open("xb") as handle:
            handle.write(encode(log))
        print("Rows",len(log.reference),"retained in full",len(log.kept))
        return
    log = decode(args.file.read_bytes())
    if args.op=="price":
        k,lo,hi = prices(log,args.row,args.residual)
        print(f"Optimum {len(log.reference)-k}/{len(log.reference)}. "
              f"Row {args.row}. All integer costs {lo} through {hi}.")
    else:
        k,ok = affordable(log,args.row,args.allowance)
        print(f"Minimum errors {k}. Row {args.row}. "
              f"Cost <= {args.allowance}: {'yes' if ok else 'no'}.")
if __name__=="__main__":
    try:
        run()
    except (KeyError,ValueError,OSError) as exc:
        raise SystemExit(str(exc)) from None
