"""Exact certificate checker for the post-hoc additive-offset question.
Python standard library. No network, model, solver, fitting or true task labels.
"""
import ast
import csv
import hashlib
import io
import json
import math
import struct
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def npy(archive, name, dtype, rows=512):
    # Read the fixed NPY 1.0, C-order, little-endian matrices in this archive.
    # Never load an object array or run code from the archive.
    blob=archive.read(name+".npy")
    require(blob[:8]==b'\x93NUMPY\x01\x00',"Unexpected NPY version")
    end=10+struct.unpack_from('<H',blob,8)[0]
    header=ast.literal_eval(blob[10:end].decode("ascii").strip())
    shape=header['shape']
    require(header["fortran_order"] is False and header['descr']==dtype,"Unexpected layout")
    require(shape[0]==rows and len(shape) in (1,2),"Unexpected shape")
    width=1 if len(shape)==1 else shape[1]
    require(1<=width<=10,"Unexpected width")
    fmt='<'+str(width)+{'<f4':'f','<i8':'q'}[dtype]
    require(len(blob)-end==rows*struct.calcsize(fmt),"Incorrect array length")
    return list(struct.iter_unpack(fmt,blob[end:]))

def winner(scores):
    return max(range(len(scores)),key=scores.__getitem__)

def read_records(path):
    result=defaultdict(dict)
    with path.open('r',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            node=int(row['node_id'])
            r=int(row['probe_class'])
            score=tuple(float(row[f's{k}']) for k in range(10) if row[f's{k}'])
            require(all(math.isfinite(x) for x in score) and 0<=r<len(score),'Bad row')
            target=result[row['condition']]
            require(node not in target,'Repeated node within condition')
            target[node]=(r,score)
    return result

def compare_source(path,cert,records):
    for name,rec in cert["cases"].items():
        raw=(path/rec["source"]).read_bytes()
        require(sha(raw)==rec["sha256"],name+" NPZ hash mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            ids=npy(z,"test_node_ids","<i8")
            scores=npy(z,"scores__cal_16__direct_hard_anchor","<f4")
            upstream=npy(z,"scores__raw_probe","<f4")
        recovered={node[0]:(winner(p),s) for node,p,s in zip(ids,upstream,scores)}
        require(records[name]==recovered,name+" source differs")
    print("All 5,120 rows match the ten original NPZ files.")

def check(cert,records,verbose=True):
    require(set(cert['cases'])==set(records) and len(records)==10,'Wrong conditions')
    total=Counter()
    rows=[]
    for name,c in cert['cases'].items():
        b=[Fraction(k,cert['bias_denominator']) for k in c['bias_numerators']]
        x=records[name]
        require(len(x)==512 and len(b)==c['class_count'],name+" shape mismatch")
        refused=[]
        top=0
        lowest=None
        groups=defaultdict(Counter)
        for node,(target,score) in x.items():
            require(len(score)==len(b),name+" width mismatch")
            j=winner(score)
            top+=int(j==target)
            groups[j][target]+=1
            # Binary32 inputs have exact rational values. The offsets are exact decimals.
            adj=[Fraction.from_float(a)+t for a,t in zip(score,b)]
            margin=adj[target]-max(v for k,v in enumerate(adj) if k!=target)
            if margin<=0:
                refused.append(node)
                require(margin<0,'A tie would require checking the tie rule')
            else:
                lowest=margin if lowest is None else min(margin,lowest)
        require(sorted(refused)==sorted(c['missed_by_witness']),name+" witness errors differ")
        lower=len(x)-len(refused)
        # Every disjoint pair has opposite targets and impossible joint inequalities.
        # Requiring weak rather than strict inequalities makes the bound tie independent.
        used=set()
        for u,v in c['disjoint_conflicts']:
            require(u!=v and u not in used and v not in used,'Overlapping conflicts')
            used.update((u,v))
            i,s=x[u]
            j,t=x[v]
            require(i!=j,'Bad targets')
            need=Fraction.from_float(s[j])-Fraction.from_float(s[i])
            cap=Fraction.from_float(t[j])-Fraction.from_float(t[i])
            require(need>cap,"No strict contradiction")
            if verbose:
                print(f"  IDs {u}, {v} require b[{i}]-b[{j}] >= {float(need):.12f} and <= {float(cap):.12f}")
        upper=len(x)-len(c['disjoint_conflicts'])
        require(upper==lower,'A non-tight bound was supplied')
        u1=sum(max(g.values()) for g in groups.values())
        u2=sum(sum(sorted(g.values(),reverse=True)[:2]) for g in groups.values())
        require([top,u1,u2,lower]==[c['top1'],c['U1'],c['U2'],c['B']],name+' totals mismatch')
        total.update(dict(n=len(x),top=top,U1=u1,U2=u2,B=lower))
        rows.append((name,top,u1,u2,lower,float(lowest)))
    # A protected target has an upper bound from its conflicting partners.
    # The supplied alternative vector reaches it. Use exact decimal fractions
    # only for the offsets. The stored scores have dyadic denominators.
    h=cert["required_row"]
    v=h["node"]
    group=records[h["condition"]]
    i,s=group[v]
    s=list(map(Fraction.from_float,s))
    b=[Fraction(t,h["denominator"]) for t in h["numerators"]]
    require(len(s)==len(b),"required witness dimension")
    must_miss=set()
    actual=set()
    for node,(j,t) in group.items():
        t=list(map(Fraction.from_float,t))
        if j!=i and s[i]-s[j]+t[j]-t[i]<=0:must_miss.add(node)
        if winner([u+z for u,z in zip(t,b)])!=j:actual.add(node)
    require(len(must_miss)==114 and must_miss==actual and v not in actual,"required-row bound")
    if verbose:print("Requiring node",v,"allows exactly",len(group)-len(actual),"matches in",h["condition"])
    require([total[k] for k in ('n','top','U1','U2','B')]==[5120,4555,4762,5024,5118],'Total mismatch')
    if verbose:
        print("condition                        top    U1    U2   B*   min winning margin for witness")
        for name,top,u1,u2,b,m in rows:
            print(f"{name:30}  {top:4}  {u1:4}  {u2:4}  {b:3}   {m:.10f}")
        print("Exact maximum for these rows with one offset per class and condition = 5,118 / 5,120.")
        print("This bound describes the recorded upstream predictions only.")
    return rows

def load():
    cert=json.loads((HERE/"certificate.json").read_text("utf-8"))
    require(sha((HERE/"records.csv").read_bytes())==cert['records_sha256'],'CSV checksum error')
    return cert,read_records(HERE/"records.csv")

if __name__=='__main__':
    cert,records=load()
    compare_source(HERE.parent,cert,records)
    check(cert,records)

