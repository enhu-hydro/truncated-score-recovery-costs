"""Verify the fixed score certificates and regenerate every partial-log exhibit."""
from pathlib import Path
from fractions import Fraction as F
import argparse
import csv
import io
import importlib.util
import json

HERE = Path(__file__).resolve().parent

def module(name):
    spec = importlib.util.spec_from_file_location(name,HERE/(name+".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

audit = module("audit")
direct = module("check_price")
check = direct.require

def render():
    path = HERE.parent/"offsets"/"records.csv"
    s,r = direct.read_frozen(path)
    cert = direct.certify(s,r)
    records = {u:(r[u],s[u]) for u in s}
    h = set(cert["H2_ids"])
    g = set(cert["unseen_class_1_ids"])
    D = F(cert["threshold"])
    out = {"verified/certificate.json":(json.dumps(cert,indent=2)+"\n").encode("ascii")}

    def emit(name,header,rows):
        buf = io.StringIO()
        w = csv.writer(buf,lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
        out["verified/"+name+".csv"] = buf.getvalue().encode("ascii")

    costs = []
    for tag,ranks,expected in (("rows",0,(7,117)),("top4",4,(89,117))):
        log = audit.freeze(records,2,ranks)
        save = audit.encode(log)
        out["observed/"+tag+".json"] = save
        partial = audit.decode(save)
        check(set(partial.kept)==h, "Retained rows")
        # Exact search, no hard-coded offsets or thresholds passed to the solver.
        k,lo,hi = audit.prices(partial,431,2)
        check(k==2 and (lo,hi)==expected, "Attainable costs")
        costs.append([tag,lo,hi])
        # Equality of all optimal exception maps on the retained set.
        core = audit.with_ref(partial,partial.kept)
        answers = list(audit.solver.optimal_outputs(core,k))
        check(len(answers)==2 and {tuple(sorted(a.items())) for a in answers}==
              {((431,2),(19131,1)),((431,2),(21775,2))},"Optimal outputs")
    check(audit.affordable(partial,431,0)==(2,False),"Unable to force at zero cost")
    check(audit.affordable(partial,19131,0)==(2,True),"Recoverable alternate")
    costs.append(["full",cert["recorded_price"],cert["recorded_price"]])
    emit("intervals",["record","minimum","maximum"],costs)

    def delta(u,j):
        return s[u][r[u]]-s[u][j]
    def fourth(u):
        return sorted(s[u],reverse=True)[3]
    def top(u):
        return sorted(range(5),key=lambda i:(-s[u][i],i))
    emit("hidden",["node","fourth_class","s2","fourth_score","s1","gap_4","gap_5","D","conflict"],
         [(u,top(u)[3],s[u][2],fourth(u),s[u][1],s[u][2]-fourth(u),delta(u,1),
           D,int(delta(u,1)<=D)) for u in sorted(g,key=lambda u:(delta(u,1),u))])
    emit("prefix",["target","rival","first","second","third","first_margin","third_margin","slack"],
         [[i,j,*p,delta(p[0],j),delta(p[2],j),
           cert["witness_slacks_except_2_to_1"].get(f"{i}->{j}","")]
          for (i,j),p in sorted(partial.prefix.items())])
    def reason(u):
        if u in h:return "retained"
        if u in g:return "hidden_1"
        return "hidden_2" if top(u)[4]==2 else "both_visible"
    emit("class2",["node","retained","last","comparison","gap_5_or_visible","forced"],
         [[u,int(u in h),top(u)[4],reason(u),delta(u,1),int(delta(u,1)<=D)]
          for u in sorted(r) if r[u]==2])
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    out = render()
    for name,data in out.items():
        if args.out:
            target = args.out/name
            target.parent.mkdir(exist_ok=True,parents=True)
            if target.exists():
                check(target.read_bytes()==data,"Different file "+name)
            else:
                with target.open("xb") as f: f.write(data)
        else:
            check((HERE/name).read_bytes()==data,"Mismatching file "+name)
        print(name,len(data),"bytes")
    print("H2 retained 38 rows. All optimum outputs verified on those rows.")
    print("Row 431. H2: 7..117. H2 + top four: 89..117. Complete: 112.")
if __name__=="__main__":
    main()
