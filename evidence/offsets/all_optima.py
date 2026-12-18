"""Independent checks of the optimal decisions. Standard library only.

1. Solve the constrained problem using just scores and upstream decisions.
2. Check the ten short witnesses and the three relevant predictions by hand
   certificates implemented below. Verify the inputs against archived NPZ files.
3. Read task labels and validation scores. Recount the competing rules and
   compare their results to the frozen replay. Report the whole optimal set.
"""
import argparse, csv, importlib.util, io, zipfile
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as F
from math import prod

HERE=Path(__file__).resolve().parent

def module(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+".py"))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

c=module("check")
d=module("derive")
ensure=c.require
KEY="Q-Amazon-s5"

def search(rows):
    result={}
    for tag,x in rows.items():
        sets=list(d.omission_sets(x,2))
        ensure(sets,tag+" requires a larger budget")
        predictions=[p for omitted,b in sets for p in d.outputs_for(x,omitted,b)]
        ensure(len(predictions)==len({tuple(sorted(t.items())) for t in predictions}),"duplicate output")
        result[tag]=sorted(predictions,key=lambda z:sorted(z.items()))
        print(tag, "optimal exceptions",result[tag])
    return result

def individual(rows,solutions):
    """Agreement lost if the named reference is required, one row at a time.
    Any row outside the intersection of optimal errors has price zero.
    No certificate, task labels, hard-coded node IDs or expected prices are used here.
    """
    output=[]
    for name,x in rows.items():
        forced=set.intersection(*(set(z) for z in solutions[name]))
        k=len(solutions[name][0])
        for node,(i,s) in x.items():
            n=len(x)
            if node not in forced:
                output.append([name,node,n-k,n-k,0])
                continue
            blocked={v for v,(j,t) in x.items() if j!=i and s[i]-s[j]+t[j]-t[i]<=0}
            surviving={v:a for v,a in x.items() if v not in blocked}
            # The fixed data require only the feasibility check at zero.
            # If another instance needs extra omissions one may increase the
            # search budget with required=[node] in derive.solve.
            ans=d.solve(surviving,0,required=[node])
            ensure(ans is not None,"pair bound not attained on these rows")
            b=ans[2]
            lost={v for v,(j,t) in x.items() if c.winner([a+b0 for a,b0 in zip(t,b)])!=j}
            ensure(lost==blocked and node not in lost,"wrong constrained witness")
            print("Required decision",name,node,"incompatible rows",len(blocked),
                  "protected maximum",n-len(blocked),"net cost",len(blocked)-k)
            output.append([name,node,n-k,n-len(blocked),len(blocked)-k])
    return output

def certificates(rows,solutions):
    cert,copy=c.load()
    c.compare_source(HERE.parent,cert,copy)
    stat=c.check(cert,copy,False)
    ensure(len(rows)==len(stat),"group count")
    witnesses=[]
    for name,top,u1,u2,B,minm in stat:
        conf=cert["cases"][name]
        ensure({len(p) for p in solutions[name]}=={len(rows[name])-B},"witness discrepancy")
        witnesses.append([name," ".join(map(str,conf["bias_numerators"])),
                          " ".join(map(str,conf["missed_by_witness"])),f"{minm:.10f}"])
    ensure(min(row[-1] for row in stat)>0.002,"witness margin")
    x=rows[KEY]
    thresholds=[]
    delta={}
    for node in (431,12017,21775,19131,11491):
        t,s=x[node]
        ensure(t==(1 if node in (431,21775) else 2),"class ID")
        delta[node]=s[2]-s[1]
        thresholds.append([node,t,"lower" if t==1 else "upper",str(delta[node]),f"{float(delta[node]):.12f}"])
    ensure(all(delta[431]>delta[t] for t in (19131,12017,11491)),"three conflicts")
    # Stability of both disjoint pairs and the third contradiction at 431.
    gap=min(delta[i]-delta[j] for i,j in ((431,12017),(21775,19131),(431,11491),(431,19131)))
    ensure(gap>F(4,1000),"contradictions after allowing perturbations")
    results=[]
    for mode,other,nums in [("A",19131,cert["cases"][KEY]["bias_numerators"]),("B",21775,[-120,-67,0,-173,-85])]:
        lost={431,other}
        b=[F(z,1000) for z in nums]
        C=len(b)
        # Direct second implementation of the closure for the short proof.
        D=[[min(s[i]-s[j] for node,(t,s) in x.items() if t==i and node not in lost)
            for j in range(C)] for i in range(C)]
        # W includes zero diagonals. A min-plus square tests paths of length <=2.
        two=[[min(D[i][k]+D[k][j] for k in range(C)) for j in range(C)] for i in range(C)]
        for k in range(C):
            for i in range(C):
                for j in range(C):D[i][j]=min(D[i][j],D[i][k]+D[k][j])
        ensure(all(D[i][i]==0 for i in range(C)),'infeasible complement')
        induced={}
        winner_gaps=[]
        for node,(r,s) in sorted(x.items()):
            adj=[z+t for z,t in zip(s,b)]
            pred=c.winner(adj)
            true_margin=adj[pred]-max(a for j,a in enumerate(adj) if j!=pred)
            ensure(true_margin>F(2,1000),'witness margin under perturbation')
            winner_gaps.append(true_margin)
            ensure((pred!=r)==(node in lost),'wrong feasible set')
            if node in lost:
                lo=min(s[pred]-s[j]-D[pred][j] for j in range(C) if j!=pred)
                ensure(lo>0,'other winners have not been excluded')
                short=min(s[pred]-s[j]-two[pred][j] for j in range(C) if j!=pred)
                ensure(short>F(6,1000),"a two-edge bound would no longer exclude the competitor")
                results.append([mode,node,pred,str(lo),f"{float(lo):.10f}",str(short),f"{float(short):.10f}"])
                if mode=="A" and node==19131:
                    t,w=x[21775]
                    u,z=x[18115]
                    chain=(s[1]-s[4])-(w[1]-w[2])-(z[2]-z[4])
                    ensure(t==1 and u==2 and chain==short==lo,"two-edge certificate for competitor 4")
                induced[node]=pred
        print("Pattern",mode,"minimum witness margin",f"{float(min(winner_gaps)):.10f}")
        ensure(induced==solutions[KEY][0 if mode=="A" else 1],"independent output test")
    ensure(prod(len(s) for s in solutions.values())==2,"number of patterns")
    return cert,witnesses,thresholds,results

def readers(config):
    with zipfile.ZipFile(HERE.parent/config["source"]) as z:
        ids=[a[0] for a in c.npy(z,"test_node_ids","<i8")]
        s=c.npy(z,"scores__cal_16__direct_hard_anchor","<f4")
        v=c.npy(z,"val_scores__cal_16__direct_hard_anchor","<f4",192)
        vr=list(map(c.winner,c.npy(z,"val_scores__raw_probe","<f4",192)))
        u=c.npy(z,"val_scores__unprompted","<f4",192)
        labels=dict(zip(ids,[a[0] for a in c.npy(z,"y_test","<i8")]))
    # Squared distances after centering and multiplying by C*q.
    # All binary32 inputs are exactly representable with denominator q.
    C=len(s[0])
    q=max(a.as_integer_ratio()[1] for y in s+v+u for a in y)
    def centered(z):
        row=[int(a*q) for a in z]
        return [C*t-sum(row) for t in row]
    val=[centered(z) for z in v]
    sums=[sum(int(a*q) for a in col) for col in zip(*u)]
    classes=sorted(set(vr))
    groups={j:[z for t,z in zip(vr,val) if t==j] for j in classes}
    means={j:[sum(col) for col in zip(*g)] for j,g in groups.items()}
    nn,nc,off,top={},{},{},{}
    for node,y in zip(ids,s):
        z=centered(y)
        top[node]=c.winner(y)
        nn[node]=vr[min(range(len(val)),key=lambda j:sum((a-b)**2 for a,b in zip(z,val[j])))]
        def distance(j):
            n=len(groups[j])
            return F(sum((n*a-b)**2 for a,b in zip(z,means[j])),n*n)
        nc[node]=min(classes,key=distance)
        off[node]=c.winner([int(a*q)*len(u)-b for a,b in zip(y,sums)])
    return labels,top,nn,nc,off

def compare(rows,solutions,cert):
    with (HERE.parent/"derived/metrics.csv").open(encoding="utf8") as f:
        log={("-".join([z["model"],z["graph"],z["split"]]),z["rule"]):(int(z["agree"]),int(z["correct"]))
             for z in csv.DictReader(f) if z["stage"]=="audit"}
    summary=[]
    detail=[]
    counts=Counter()
    for name,x in rows.items():
        z=cert["cases"][name]
        y,top,nn,nc,off=readers(z)
        r={i:t for i,(t,_) in x.items()}
        def hit(p,g):
            return sum(p[i]==g[i] for i in r)
        def results(p):
            return hit(p,r),hit(p,y)
        for k,h in [("probe",r),("H16_top",top),("H16_nn",nn),("H16_centroid",nc),("H16_offset",off)]:
            ensure(results(h)==log[name,k],name+" "+k+" vs original replay")
        maps=[r|p for p in solutions[name]]
        attainable={results(m) for m in maps}
        ensure(len(attainable)==1,"report separate outcomes if utilities differ")
        B,Y=attainable.pop()
        ensure(B==z["B"],"count")
        a=hit(off,r)
        if name==KEY:
            ensure(off[431]==2 and r[431]==1,"estimated offset decision")
            print("Estimated shift at node 431 gives",off[431],"and the probe gives",r[431])
        summary.append([name,len(r),hit(top,r),z["U1"],z["U2"],a,hit(nc,r),hit(nn,r),B,
                        len(r)-B,B-a,hit(r,y),hit(top,y),hit(off,y),hit(nc,y),hit(nn,y),Y])
        for i in sorted(r):
            if any(m[i]!=r[i] for m in maps) or nn[i]!=r[i]:
                detail.append([name,i,r[i],y[i],maps[0][i],maps[-1][i],nn[i]])
                counts[name]+=1
    summary.append(["Total"]+[sum(col) for col in list(zip(*summary))[1:]])
    ensure(summary[-1][1:]==[5120,4555,4762,5024,4826,5102,5119,5118,2,292,
                              3429,3008,3273,3418,3429,3430],"full totals")
    ensure(counts=={KEY:3},"disputed rows")
    return summary,detail

def emit(out,name,header,rows):
    f=io.StringIO()
    w=csv.writer(f,lineterminator="\n")
    w.writerow(header.split())
    w.writerows(rows)
    data=f.getvalue().encode("utf-8")
    if out is None:
        ensure((HERE/"verified"/(name+".csv")).read_bytes()==data,name+" CSV differs")
    else:
        with (out/(name+".csv")).open("xb") as g:g.write(data)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="Write the six CSVs to a new directory instead of comparing.")
    out=p.parse_args().out
    if out:out.mkdir(parents=True,exist_ok=False)
    rows=d.inputs(HERE/"records.csv")
    solutions=search(rows)
    prices=individual(rows,solutions)
    cert,witnesses,thresholds,results=certificates(rows,solutions)
    summary,detail=compare(rows,solutions,cert)
    ensure([p for p in prices if p[-1]]==[[KEY,431,510,398,112]],"individual constraint")
    emit(out,"individual","condition node best required_best cost",prices)
    emit(out,"bounds","condition n top U1 U2 O NC NN best minimum_errors gap probe_y top_y O_y NC_y NN_y best_y",summary)
    emit(out,"witnesses","condition millioffsets missed min_positive_margin",witnesses)
    emit(out,"thresholds","node probe side exact rounded",thresholds)
    emit(out,"forced","pattern node output exact rounded two_edges_exact two_edges_rounded",results)
    emit(out,"disputed","condition node probe truth A B NN",detail)
    print("Two optimal decision vectors. Each matches 5,118 probes and 3,430 task labels.")
    print("Validation 1-NN matches 5,119 probes and 3,429 task labels. Six tables", "written." if out else "verified.")
