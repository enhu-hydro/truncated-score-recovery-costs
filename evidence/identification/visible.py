"""Verify the Qwen--Amazon witness and residual ambiguity using only a partial log.

The general price solver is audit.py. This shorter certificate assumes the
input is a compatible Qwen--Amazon record. It uses no full-table scores, task
labels, results or search routines. Repeated --seen options supply exact
class-1 scores for individual free rows in the named top-four log.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import argparse


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def certificate(path, seen=()):
    log = json.loads(path.read_bytes())
    C, q, K = log["classes"], log["budget"], log["ranks"]
    check((C,q)==(5,2) and K in (0,4), "Expected the case log with K = 0 or 4")
    J = range(C)
    r = dict(log["ref"])
    keep = {u:tuple(map(F,a)) for u,a in log["kept"]}
    partial = {u:{i:F(x) for i,x in v} for u,v in log["visible"]}
    P = {(i,j):ids for i,j,ids in log["prefix"]}
    check(len(r)==len(log["ref"])==512 and len(keep)==len(log["kept"])
          and len(partial)==len(log["visible"]) and len(P)==len(log["prefix"])==20
          and not keep.keys() & partial.keys() and keep.keys() | partial.keys() == r.keys()
          and set(r.values())==set(J), "Log structure")
    check(all(len(v)==C for v in keep.values()) and
          all(len(v)==K and set(v)<=set(J) for v in partial.values()),"Row structure")
    check(set(keep)=={u for ids in P.values() for u in ids},"Prefix union")

    def margin(u,j):
        return keep[u][r[u]]-keep[u][j]

    def gap(u):
        return keep[u][2]-keep[u][1]

    # Recover no more than 510. These lower and upper demands are disjoint.
    pairs = ((431,12017),(21775,19131))
    check(len({v for pair in pairs for v in pair})==4,"Pair disjointness")
    for a,b in pairs:
        check(r[a]==1 and r[b]==2 and gap(a)>gap(b),"Opposing bounds")
    D = gap(431)
    bias = (F('-0.100'), D, F(0), F('-0.140'), F('-0.054'))
    for i in J:
        for j in J:
            if i==j:
                continue
            head = sorted((u for u in keep if r[u]==i),key=lambda u:(margin(u,j),u))[:3]
            check(len(head)==3 and head==P[i,j],"Prefix order")
            if (i,j)==(2,1):
                check(margin(head[2],j)<D-F(1,2048),"Both free gaps clear the prefix")
            else:
                slack = margin(head[2 if i==2 else 0],j)+bias[i]-bias[j]
                check(slack>0 or (slack==0 and i<j),"Common witness")
    for v in ((-119,-46,0,-164,-76),(-120,-67,0,-173,-85)):
        miss = [u for u,s in keep.items()
                if max(J,key=lambda j:s[j]+F(v[j],1000))!=r[u]]
        check(len(miss)==q,"Attained optimum")
    core2 = [u for u in keep if r[u]==2]
    check(all(gap(u)<=D for u in core2),"Retained conflicts")
    free = []
    fixed = 0
    for u,s in sorted(partial.items()):
        if r[u]!=2:
            continue
        if not K:
            free.append(u)
        elif 1 not in s:
            check(2 in s and s[2]-min(s.values())<D-F(1,2048),"Both free gaps keep class 1 last")
            free.append(u)
        else:
            check((s[2] if 2 in s else min(s.values()))-s[1]<=D,"Visible upper bound")
            fixed += 1

    observations = {}
    for key,value in seen:
        u,t = int(key),F(value)
        check(K==4 and u in free and u not in observations, "Invalid or repeated free row")
        s = partial[u]
        j = max(s,key=lambda j:(-s[j],j))
        check(t<s[j] or (t==s[j] and j<1),"Retrieved class 1 must remain last")
        w = P[2,1][-1]
        diff = s[2]-t
        check(diff>gap(w) or (diff==gap(w) and w<u),"Retrieved gap changed prefix")
        observations[u] = int(diff<=D)
    p = sum(observations.values())
    left = [u for u in free if u not in observations]
    lo = len(core2)+fixed+p-q
    return len(keep),len(core2),fixed,D,p,lo,lo+len(left),left


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log",type=Path)
    ap.add_argument("--seen",action="append",nargs=2,default=[],metavar=("NODE","SCORE_1"))
    ap.add_argument("--allowance",type=int,default=100)
    arg = ap.parse_args()
    try:
        n,h,c,d,p,lo,hi,ids = certificate(arg.log,arg.seen)
    except (ValueError,KeyError,IndexError,ZeroDivisionError) as err:
        ap.error(str(err))
    print(f"{n} complete rows. Minimum misses 2. Threshold {d}.")
    print(f"Conflicts retained {h}, determined outside {c}, retrieved {p}.")
    print(f"All integer costs {lo} through {hi}.")
    t=arg.allowance
    decision = "yes" if hi<=t else "no" if lo>t else "undetermined"
    print(f"Cost <= {t}: {decision}.")
    print(f"{len(ids)} free rows in node-ID order:",*ids)
