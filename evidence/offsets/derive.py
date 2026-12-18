"""Recompute the optimum without using the supplied offsets, pair IDs or output counts.
The default cap is two errors per condition. In single-row mode the same cap
also applies to remaining errors after removing necessary conflicts. Raising
the cap can be expensive. Uses the Python standard library only.
"""
from pathlib import Path
from fractions import Fraction
from math import lcm
from collections import defaultdict
import argparse
import csv

def inputs(filename):
    result=defaultdict(dict)
    with filename.open("r",encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        header=reader.fieldnames or []
        scores=[h for h in header if h.startswith("s") and h[1:].isdigit()]
        if len(scores)<2 or scores!=[f"s{j}" for j in range(len(scores))]:
            raise ValueError("Need consecutive score columns s0,s1,..., with at least two classes")
        for row in reader:
            cells=[row[k] for k in scores]
            while cells and cells[-1]=="":cells.pop()
            if len(cells)<2 or not all(cells):raise ValueError("Only trailing scores can be blank")
            ss=tuple(Fraction.from_float(float(cell)) for cell in cells)
            ident=int(row["node_id"])
            if not row["condition"]:raise ValueError("Missing condition")
            group=result[row["condition"]]
            if ident in group:
                raise ValueError("Duplicate ID within one condition")
            group[ident]=(int(row["probe_class"]),ss)
    if not result:raise ValueError("No score rows")
    return result

def prepare(data):
    c=len(next(iter(data.values()))[1])
    q=1
    for _,x in data.values():
        for value in x:
            q=lcm(q,value.denominator)
    denom=(c+1)*q
    # A row with target i requires b[j]-b[i] < score[i]-score[j] for all j != i.
    # Rational input, including constructed endpoint tables. On a simple cycle, a positive sum in 1/q units
    # is at least 1. Multiplying by c+1 and subtracting 1 per edge turns
    # strict feasibility into an integer difference-constraint problem.
    all_edges=defaultdict(list)
    for key,(i,y) in data.items():
        if len(y)!=c or not 0<=i<c: raise ValueError("Class mismatch")
        for j in range(c):
            if i==j:continue
            w=q*(y[i]-y[j])
            if w.denominator!=1:raise ValueError("Non-integral scaled margin")
            all_edges[i,j].append((w.numerator*(c+1)-1,key))
    for v in all_edges.values():v.sort()
    return c,denom,all_edges

def prefix_rows(data,k):
    """The union of the essential rows, for a nonnegative error budget."""
    if k<0:raise ValueError("negative budget")
    _,_,edges=prepare(data)
    keep={node for pairs in edges.values() for _,node in pairs[:k+1]}
    return {node:row for node,row in data.items() if node in keep}

def feasible(c,all_edges,skip):
    # Compress the active inequalities for each ordered pair of classes.
    edges=[]
    for (i,j),candidates in all_edges.items():
        # At most len(skip)+1 tests. This is the implicit prefix reduction.
        for w,node in candidates:
            if node not in skip:
                edges.append((i,j,w,node))
                break
    d=[0]*c
    prev=[None]*c
    for _ in range(c):
        last=None
        for i,j,w,node in edges:
            if d[i]+w<d[j]:
                d[j]=d[i]+w
                prev[j]=(i,node,w)
                last=j
        if last is None:
            return d,()
    u=last
    for _ in range(c):u=prev[u][0]
    start=u
    nodes=[]
    total=0
    while True:
        u,row,w=prev[u]
        nodes.append(row)
        total+=w
        if u==start:break
        if len(nodes)>c:raise RuntimeError("Broken predecessor chain")
    if total>=0 or len(set(nodes))!=len(nodes):
        raise RuntimeError("Invalid cycle")
    return None,tuple(nodes)

def omission_sets(data,limit,required=()):
    """Yield all minimum omission sets (and one witness each) up to limit.
    The first feasible budget is exhaustive. No task labels are accepted.
    Scores are exact Fractions. Data keys are distinct sortable row IDs.
    Row IDs in required may never be omitted. An exhaustive empty search
    up to limit can also result from incompatible required decisions.
    """
    required=frozenset(required)
    if not required.issubset(data):raise ValueError("Unknown required row")
    c,denom,edges=prepare(data)
    def search(skip,left,seen):
        if skip in seen:return
        seen.add(skip)
        d,cycle=feasible(c,edges,skip)
        if d is not None:
            bias=tuple(Fraction(x,denom) for x in d)
            misses=set()
            for node,(target,s) in data.items():
                vals=[v+t for v,t in zip(s,bias)]
                if max(range(c),key=vals.__getitem__)!=target:misses.add(node)
                elif any(vals[target]<=t for j,t in enumerate(vals) if j!=target):
                    raise RuntimeError("Non-strict match")
            if misses!=skip or left:raise RuntimeError("Depth or decision mismatch")
            yield tuple(sorted(misses)),bias
        elif left:
            # A feasible descendant removes at least one witness row.
            for node in cycle:
                if node in required:continue
                yield from search(skip|{node},left-1,seen)
    for k in range(limit+1):
        found=False
        for answer in search(frozenset(),k,set()):
            found=True
            yield answer
        if found:return

def solve(data,limit,required=()):
    for missed,bias in omission_sets(data,limit,required):
        return len(missed),list(missed),list(bias)
    return None

def condition_on(data,node,limit):
    """Optimize after requiring a single row. The cap excludes forced pair losses.
    Return pair-conflict IDs and either None (exhausted) or a complete witness.
    """
    if node not in data:raise ValueError("Unknown required row")
    if limit<0:raise ValueError("Negative search cap")
    i,s=data[node]
    if len(s)<2 or not 0<=i<len(s):raise ValueError("Class mismatch")
    blocked=set()
    for v,(j,t) in data.items():
        if len(t)!=len(s) or not 0<=j<len(s):raise ValueError("Class mismatch")
        if i!=j and s[i]-s[j]+t[j]-t[i]<=0:blocked.add(v)
    remain={v:row for v,row in data.items() if v not in blocked}
    result=solve(remain,limit,required=[node])
    if result is None:return sorted(blocked),None
    k,miss,b=result
    actual={v for v,(j,t) in data.items()
            if max(range(len(t)),key=lambda h:t[h]+b[h])!=j}
    if node in actual or actual!=blocked.union(miss):raise RuntimeError("Required witness failed")
    return sorted(blocked),(k+len(blocked),sorted(actual),b)

def distances(data,skip):
    """Original strict edge weights, before integer slack. None is infinity."""
    c=len(next(iter(data.values()))[1])
    D=[[Fraction(0) if i==j else None for j in range(c)] for i in range(c)]
    for node,(t,s) in data.items():
        if node in skip:continue
        for j in range(c):
            u=s[t]-s[j]
            if D[t][j] is None or u<D[t][j]:D[t][j]=u
    for h in range(c):
        for i in range(c):
            if D[i][h] is None:continue
            for j in range(c):
                if D[h][j] is None:continue
                u=D[i][h]+D[h][j]
                if D[i][j] is None or u<D[i][j]:D[i][j]=u
    return D

def force_gap(s,i,D):
    """None signals an unbounded competitor. Nonnegative certifies label i."""
    if any(v is None for v in D[i]):return None
    return min(s[i]-s[j]-D[i][j] for j in range(len(s)) if i!=j)

def outputs_for(data,skip,bias):
    """All simultaneous decisions on omitted rows for one optimal omission set.
    Use the shortest-path test first. Where it leaves a choice, append the
    proposed targets and recheck the whole system. Costs grow exponentially.
    """
    from itertools import product
    if not skip:
        yield {}
        return
    D=distances(data,skip)
    options=[]
    for node in skip:
        t,s=data[node]
        values=[a+b for a,b in zip(s,bias)]
        i=max(range(len(s)),key=values.__getitem__)
        if i==t:raise RuntimeError("The witness must disagree here")
        gap=force_gap(s,i,D)
        options.append([i] if gap is not None and gap>=0 else [j for j in range(len(s)) if j!=t])
    for seq in product(*options):
        output=dict(zip(skip,seq))
        constrained={node:(output.get(node,r),s) for node,(r,s) in data.items()}
        if solve(constrained,0) is not None:yield output

def optimal_outputs(data,limit,required=()):
    for skip,bias in omission_sets(data,limit,required):
        yield from outputs_for(data,skip,bias)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-errors",type=int,default=2)
    p.add_argument("--offsets",action="store_true")
    p.add_argument("--table",type=Path,default=Path(__file__).resolve().parent/"records.csv",
                   help="A different table with the same schema. No reference certificate is used.")
    p.add_argument("--outputs",action="store_true",help="List the exception dictionaries for all optimal outputs.")
    p.add_argument("--require",nargs=2,metavar=("CONDITION","ROW_ID"),
                   help="Compute best agreement if this one target must be matched. "
                        "The cap for the constrained search excludes rows in direct conflict.")
    args=p.parse_args()
    if args.max_errors<0:p.error("--max-errors must be nonnegative")
    records=inputs(args.table)
    if args.require:
        if args.outputs:p.error("--outputs enumerates unrestricted optima only. Run it separately.")
        tag,raw=args.require
        try:node=int(raw)
        except ValueError:p.error("ROW_ID must be an integer")
        if tag not in records or node not in records[tag]:p.error("Condition or row ID not found")
        rows=records[tag]
        n=len(rows)
        base=solve(rows,args.max_errors)
        blocked,req=condition_on(rows,node,args.max_errors)
        print(f"{tag}  required row {node}  target {rows[node][0]}  direct conflicts {len(blocked)}")
        if base is not None:print("Unrestricted maximum",n-base[0],"of",n)
        else:print("Unrestricted maximum at most",n-args.max_errors-1)
        if req is not None:
            print("Required maximum",n-req[0],"of",n)
            if args.offsets:print("Required offsets",", ".join(map(str,req[2])))
        else:print("Required maximum at most",n-len(blocked)-args.max_errors-1)
        if req is not None and base is not None:print("Cost in agreements",req[0]-base[0])
        else:print("Exact cost unknown at this cap.")
        raise SystemExit(0)
    complete=True
    ok=count=0
    for name,rows in records.items():
        answer=solve(rows,args.max_errors)
        if answer is None:
            print(name,"lower bound on missed rows",args.max_errors+1)
            complete=False
            continue
        k,misses,b=answer
        count+=len(rows)
        ok+=len(rows)-k
        print(f"{name:30} {len(rows)-k}/{len(rows)}  misses on one optimal solution {misses}")
        if args.outputs:
            for s in optimal_outputs(rows,k):
                print("  Exceptions to the probe (row ID to predicted class)",s)
        if args.offsets:print("  offsets",", ".join(map(str,b)))
    if complete:
        print(f"Exact optimum {ok}/{count}")
    else:
        print("Search depth exhausted. No global optimum reported.")

