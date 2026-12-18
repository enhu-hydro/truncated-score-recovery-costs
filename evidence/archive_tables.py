"""Build the supplementary archive tables from verified CSVs. Imported by exhibits.py."""
import csv
from pathlib import Path
SRC = Path(__file__).resolve().parent / "derived"
def read(name, **where):
    with (SRC/(name+".csv")).open(encoding="utf8") as f:
        return [x for x in csv.DictReader(f) if all(x[k] == str(v) for k,v in where.items())]
def one(name,**where):
    rec, = read(name,**where)
    return rec
def verified(name):
    path=SRC.parent/"offsets"/"verified"/(name+".csv")
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def repair_tables():
    total=verified("bounds")[-1]
    rows={x["condition"]:x for x in verified("bounds")[:-1]}
    order=["Q-Cora-s4","Q-Amazon-s5","Q-WikiCS-s5","V-WikiCS-s5",
           "V-Cora-s4","V-PubMed-s5","Q-Actor-s5","Q-PubMed-s5","V-Actor-s5","V-Amazon-s5"]
    assert set(order)==set(rows)
    write("decisions",[[r[k] for k in ("node","probe","truth","A","B","NN")] for r in verified("disputed")])
    z={v["condition"]:v for v in verified("witnesses")}
    body=[]
    for k in order:
        r=z[k]
        b=r["millioffsets"]
        values="0" if set(b.split())=={"0"} else ", ".join(b.split())
        body.append([k[:-3].replace("-","--"),"$"+values+"$",r["missed"].replace(" ",", ") or "--",
                     r["min_positive_margin"]])
    write("witnesses",body)
    write("force",[[r[k] for k in ("pattern","node","output","rounded")] for r in verified("forced")])
    t=dict(MaxB="best",MissB="minimum_errors",Gap="gap",Offset="O",Near="NN",BestY="best_y",
           OffsetY="O_y",NearY="NN_y")
    commands=[r"\newcommand{\val"+key+"}{"+as_num(total[value])+"}" for key,value in t.items()]
    commands.append(r"\newcommand{\valMissO}{"+as_num(int(total["n"])-int(total["O"]))+"}")
    z,=[rec for rec in verified("individual") if int(rec["cost"])>0]
    for name,col in [("Cost","cost"),("Required","required_best")]:
        commands.append(r"\newcommand{\val"+name+"}{"+as_num(z[col])+"}")
    write("optima",commands)

def as_num(i):
    return format(int(i),",")
def write(name, rows):
    text = "\n".join(r if isinstance(r,str) else " & ".join(map(str,r))+r" \\" for r in rows)
    (OUT/"tables"/(name+".tex")).write_bytes((text+"\n").encode("utf8"))
def headline():
    seq = ["Cora","Actor","Amazon","PubMed","WikiCS"]
    masks=[]
    for g in seq:
        r=one("overlap",graph=g)
        masks.append([g,r["split"][1:]]+[as_num(r[k]) for k in ("classes","nodes","train","val","test","screen_overlap","old_masks","different_probes")])
    write("masks",masks)

def tables():
    headline()
    rules = [("top","Top 1"),("total","Token sum"),("offset","Offset"),
             ("centroid","Centroid"),("nn","1-NN")]
    detailed = []
    for m in ("Q","V"):
        for g in ("Cora","Actor","Amazon","PubMed","WikiCS"):
            where = dict(stage="audit",graph=g,model=m)
            met = {x["rule"]:x for x in read("metrics",**where)}
            for step in ("16","64"):
                detailed.append([m,g,step,met["probe"]["correct"]]+[
                    str(met["H"+step+"_"+t]["agree"])+"/"+str(met["H"+step+"_"+t]["correct"]) for t,_ in rules])
        detailed.append(r"\midrule")
    write("details",detailed[:-1])
def log_rows(name):
    with (SRC.parent/"identification"/"verified"/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def log_tables():
    from fractions import Fraction
    from collections import Counter
    import json
    rec=log_rows("prefix")
    hist=log_rows("hidden")
    verified_dir=SRC.parent/"identification"/"verified"
    cert=json.loads((verified_dir/"certificate.json").read_text(encoding="utf8"))
    def fmt(x):
        return f"{float(Fraction(x)):.7f}"
    body=[]
    for row in rec:
        if body and row["rival"]==("0" if row["target"]!="0" else "1"):
            body.append(r"\addlinespace[1pt]")
        body.append([row["target"],row["rival"],row["first"],row["second"],row["third"],
                     "$"+fmt(row["first_margin"])+"$","$"+fmt(row["third_margin"])+"$",
                     "$"+fmt(row["slack"])+"$" if row["slack"] else "--"])
    write("logprefix",body)
    nums={r["record"]:r for r in log_rows("intervals")}
    counts=Counter(r["comparison"] for r in log_rows("class2"))
    unresolved=counts["hidden_1"]
    count=sum(int(r["conflict"]) for r in hist)
    hs=len(cert["H2_ids"])
    commands={"Kept":hs,"Contrast":len(hist),"TrueZ":count,
              "LFirst":nums["rows"]["minimum"],"LTop":nums["top4"]["minimum"],
              "UC":nums["rows"]["maximum"],"TabTwo":counts["retained"],
              "Unknown":cert["outside_class_2"],"Known":counts["hidden_2"]+counts["both_visible"]}
    assert unresolved==len(hist)
    write("logvalues",[r"\newcommand{\rec"+key+"}{"+str(v)+"}" for key,v in commands.items()])
    row,=[r for r in hist if r["node"]=="1166"]
    write("lastcase",[
        r"\newcommand{\gapFour}{"+fmt(row["gap_4"])+"}",
        r"\newcommand{\gapFive}{"+fmt(row["gap_5"])+"}"])


def build(out):
    global OUT
    OUT=out
    (OUT/'tables').mkdir(exist_ok=True,parents=True)
    log_tables()
    repair_tables()
    tables()
