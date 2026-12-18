"""Deterministic replay of the score audit. No network, model, or tensor framework."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results"
V = ROOT / "v18"
DATA = defaultdict(list)
HARD = "direct_hard_anchor"
SAME = "learned_same_input_c_anchors"
FULL = "learned_full_hv_all_anchors"
TAG = {"qwen15": "Q", "vicuna7b": "V"}
G = dict(cora="Cora", pubmed="PubMed", actor="Actor", wikics="WikiCS",
         amazon_ratings="Amazon")
ORDER = list(G)

def check(ok, message):
    if not ok:
        raise ValueError(message)

def rows(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines() if s.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit_inputs():
    lock = json.loads((HERE / "PACKAGE_SHA256_LOCK.json").read_text("utf8"))
    check(len(lock["files"]) == lock["file_count"], "lock count")
    for item, expected in lock["files"].items():
        check(sha(HERE / item) == expected, "checksum " + item)
    print(len(lock["files"]), "archived inputs verified")

def n(mask):
    return int(np.count_nonzero(mask))

def center(x):
    return x - x.mean(1, keepdims=True)

def decode(test, val, target):
    """The only supervision is the aligned validation probe prediction."""
    x, w = center(test), center(val)
    classes = np.unique(target)
    z = np.stack([w[target == c].mean(0) for c in classes])
    def index(ref):
        return np.linalg.norm(x[:, None, :] - ref[None, :, :], axis=2).argmin(1)
    return dict(top=test.argmax(1), centroid=classes[index(z)], nn=target[index(w)])

def audit_matrix(r, j, k):
    # Rows index probe decisions, columns index winning candidates.
    hist = np.bincount(r*k+j, minlength=k*k).reshape(k, k)
    optimum = int(hist.max(0).sum())
    check(int(hist.trace()) == n(r == j) <= optimum <= len(j), "bounds")
    return hist, optimum

def list_limit(hist, m):
    """Maximum matches if each observed winner has at most m possible outputs."""
    check(int(m)==m and m>=1, "list size must be a positive integer")
    return int(np.sort(hist,axis=0)[-int(m):].sum())

def compare_readers(header, ids, hist, y, r, j, k, scores, vs, rv):
    """Decompose the fixed audit rows. No mapping is fitted for future nodes."""
    u = hist.argmax(0)[j]
    ambiguous = int(np.sum((hist>0).sum(0)>1))
    win = np.unique(j)
    check(np.all((hist[:,win]==hist[:,win].max(0)).sum(0)==1), "tied column maximum")
    check(np.all((scores==scores.max(1,keepdims=True)).sum(1)==1), "tied winner")
    w = center(vs)
    z = np.stack([w[rv==c].mean(0) for c in np.unique(rv)])
    dist = np.linalg.norm(center(scores)[:,None,:]-z[None,:,:],axis=2)
    check(np.all((dist==dist.min(1,keepdims=True)).sum(1)==1), "tied centroid")
    max_k = 0
    for name in win:
        mask = j==name
        counts = sorted([int(x) for x in hist[:,name] if x],reverse=True)
        top = int(hist[:,name].argmax())
        l1,l2 = counts[0],sum(counts[:2])
        decoded = np.unique(k[mask])
        max_k = max(max_k,len(decoded))
        # A post hoc dictionary for this observed condition and winner only.
        ordinal = np.searchsorted(decoded,k[mask])
        check(np.array_equal(decoded[ordinal],k[mask]),"dictionary")
        agree = n((k==r)&mask)
        DATA["winning_names"].append(dict(**header,winner=int(name),size=n(mask),
            majority=top,frequencies=" ".join(map(str,counts)),top=int(hist[name,name]),
            one=l1,two=l2,centroid=agree,extra=agree-l1,over_two=agree-l2,
            nc_distinct=len(decoded),nc_labels=" ".join(map(str,decoded)),
            nc_only=n(mask&(k==r)&(u!=r)),name_only=n(mask&(k!=r)&(u==r))))
    masks = {"both":(u==r)&(k==r), "nc_only":(u!=r)&(k==r),
             "name_only":(u==r)&(k!=r), "neither":(u!=r)&(k!=r)}
    stats = {}
    for label,mask in masks.items():
        stats[label] = n(mask)
        stats[label+"_true"] = n(mask & (r==y))
    for i in np.flatnonzero(masks["nc_only"]):
        DATA["centroid_only"].append(dict(**header,node=int(ids[i][1]),winner=int(j[i]),
            probe=int(r[i]),majority=int(u[i]),probe_correct=int(r[i]==y[i])))
    check(sum(n(mask) for mask in masks.values())==len(j),"pair count")
    check(stats["nc_only"]-stats["name_only"]==n(k==r)-list_limit(hist,1),"signed gap")
    DATA["paired_readers"].append(dict(**header, winners=len(win), mixed=ambiguous,
        top=n(r==j), one=n(u==r), two=list_limit(hist,2), three=list_limit(hist,3),
        centroid=n(k==r), max_nc_outputs=max_k, **stats, oracle_correct=n(u==y),
        centroid_correct=n(k==y), **transition(u,k,y)))

def audit_totals():
    pairs=DATA["paired_readers"]
    check(len(pairs)==10,"audit conditions")
    names=DATA["winning_names"]
    total={key:sum(row[key] for row in pairs)
           for key in list(pairs[0])[4:] if key!="max_nc_outputs"}
    total["max_centroid_outputs"]=max(row["max_nc_outputs"] for row in pairs)
    total["unique_nc_only"]=len({(r["graph"],r["node"]) for r in DATA["centroid_only"]})
    total["triple_outputs"]=sum(r["nc_distinct"]==3 for r in names)
    total["columns_positive"]=sum(r["extra"]>0 for r in names)
    total["columns_tied"]=sum(r["extra"]==0 for r in names)
    for key in ["one","two","centroid","nc_only","name_only"]:
        check(sum(r[key] for r in names)==total[key], "column aggregation "+key)
    check(total["one"]+total["nc_only"]-total["name_only"]==total["centroid"],"net")
    DATA["paired_totals"].append(total)
    print("Top 1, one output, two outputs, centroid:",
          *[total[k] for k in ("top","one","two","centroid")])

def transition(a, b, y):
    gain, loss = n((a != y) & (b == y)), n((a == y) & (b != y))
    other = n((a != b) & (a != y) & (b != y))
    check(n(a != b) == gain + loss + other, "transition")
    check(n(b == y) - n(a == y) == gain - loss, "accuracy")
    return dict(changed=n(a != b), fixed=gain, broken=loss, both_wrong_changed=other)

def fscore(y, a):
    return np.mean([2*n((a == c) & (y == c))/(n(y == c)+n(a == c))
                    for c in np.union1d(y, a)])

def sign_p(x):
    values = np.array(x)
    return np.mean([abs(np.dot(values, signs)) >= abs(values.sum())-1e-11
                    for signs in itertools.product([-1, 1], repeat=len(x))])

def evaluate(filename, index, records, registry):
    m, g, split = filename.stem.split("__")[:3]
    screen = "screen" in filename.parent.name
    stage = "screen" if screen else ("control" if split == "s3" else "audit")
    header = dict(stage=stage, model=TAG[m], graph=G[g], split=split)
    meta = None if screen else records[m, g, split]
    if meta:
        check(sha(filename) == meta["npz_sha256"], "JSONL pairing")
    with np.load(filename, allow_pickle=False) as f:
        a = {key: f[key] for key in f.files}
    for part in ("val", "test"):
        ids = a[part+"_node_ids"]
        check(len(set(ids)) == len(ids) and set(ids) <= set(index[g+"__"+split+"__"+part]), "IDs")
        check(np.array_equal(a["y_"+part], index[g+"__y"][ids]), "labels")
    check(not set(a["val_node_ids"]) & set(a["test_node_ids"]), "val/test leak")
    y = a["y_test"]
    r = a["scores__raw_probe"].argmax(1)
    rv = a["val_scores__raw_probe"].argmax(1)
    k = a["scores__raw_probe"].shape[1]
    ids = [(g, int(i)) for i in a["test_node_ids"]]
    registry[stage, g, split, m] = (ids, r)
    all_predictions = {"probe": r}
    def arm(key, label, history=None):
        scores = a["scores__"+key].astype(float)
        vs = a["val_scores__"+key].astype(float)
        check(np.isfinite(scores).all() and np.isfinite(vs).all(), key)
        out = decode(scores, vs, rv)
        if meta:
            u = a["val_scores__unprompted"].astype(float).mean(0)
            out["offset"] = (scores-u).argmax(1)
            out["total"] = (scores * np.asarray(meta["class_token_lengths"])).argmax(1)
            # The original learned-arm logs transferred the Hard16 codebook.
            # Retain this prediction as a separate diagnostic.
            logged_centroid = "centroid"
            if label.startswith(("Same","Full")):
                logged_centroid = "transfer"
                reference = a["val_scores__cal_16__"+HARD].astype(float)
                out["transfer"] = decode(scores, reference, rv)["centroid"]
            for method, name in zip(("top",logged_centroid,"offset","total"),
                                     ("orig_mean_lp","val_nearest_centroid","minus_val_unp","total_seq_lp")):
                logged = history["readout_rules"].get(name)
                if logged is None:
                    continue
                for quantity, value in (("correct", n(out[method] == y)), ("probe_agree_n", n(out[method] == r))):
                    check(logged[quantity] == value, f"{filename.stem} {label} {method} {quantity} {logged[quantity]} vs {value}")
        hist, ustar = audit_matrix(r, out["top"], k)
        if stage=="audit" and label=="H16":
            compare_readers(header,ids,hist,y,r,out["top"],out["centroid"],scores,vs,rv)
        DATA["ceilings"].append(dict(**header, arm=label, size=len(y), diagonal=n(out["top"] == r),
            upper=ustar, forced=len(y)-ustar, centroid=n(out["centroid"] == r),
            nn=n(out["nn"] == r), excess=n(out["centroid"] == r)-ustar))
        if label in ("H16","H64"):
            for c in np.unique(r):
                va, te = n(rv==c), n(r==c)
                good_va = n((vs.argmax(1)==c)&(rv==c))
                good_te = n((out["top"]==c)&(r==c))
                DATA["alerts"].append(dict(**header, arm=label, probe=int(c), val=va, val_hits=good_va,
                    test=te, test_hits=good_te, alert=int(good_va<0.95*va), failure=int(good_te<0.95*te)))
        for i,j in zip(*np.nonzero(hist)):
            DATA["buckets"].append(dict(**header, arm=label, winner=int(j), probe=int(i),
                count=int(hist[i,j]), column_n=int(hist[:,j].sum()), column_max=int(hist[:,j].max())))
        for method, z in out.items():
            all_predictions[label+"_"+method] = z
        if label == "H16" and g == "cora" and m == "qwen15":
            for i in np.flatnonzero(out["top"] == 3):
                DATA["cora"].append(dict(node=int(a["test_node_ids"][i]), probe=int(r[i]),
                    centroid=int(out["centroid"][i]), pm_minus_ga=scores[i,3]-scores[i,1],
                    pm_minus_theory=scores[i,3]-scores[i,6]))
    if screen:
        for key, label in [(HARD,"H16"),("direct_val_best","Best"),(SAME,"Same"),(FULL,"Full")]:
            arm(key, label)
    else:
        for step in ("16","64"):
            prefix = "cal_"+step
            block = meta["trajectory_2x2"][prefix]
            for key in block["static_arms"]:
                label = "H"+step if key == HARD else "T"+key[-3:]+"_"+step
                arm(prefix+"__"+key, label, block["static_arms"][key])
                if key == block["chosen_static_arm_orig"]:
                    DATA["selection"].append(dict(**header, step=int(step), chosen=label))
                    for method in ("top","centroid","nn","offset","total"):
                        all_predictions["Best"+step+"_"+method] = all_predictions[label+"_"+method]
        for key, label in ((SAME,"Same"),(FULL,"Full")):
            for z in meta["learned_arms"][key]:
                seed = str(z["train_seed"])
                arm(key+"__ts"+seed, label+seed, z)
    for name, z in all_predictions.items():
        DATA["metrics"].append(dict(**header, rule=name, size=len(r), agree=n(r==z),
            correct=n(y==z), macro_f1=fscore(y,z), **transition(r,z,y)))
        if name.startswith(("H16_","H64_")):
            for c in np.unique(r):
                mask = r == c
                DATA["groups"].append(dict(**header, rule=name, probe=int(c),
                    class_name=str(c) if screen else meta["class_names"][c],
                    val=n(rv==c), assigned=n(mask), agree=n((r==z)&mask),
                    correct=n((y==z)&mask), true_n=n(y==c), true_positive=n((z==c)&(y==c))))
    for left, right in [("H16_top","H16_centroid"), ("H16_top","H16_nn"),
                         ("H16_centroid","H16_nn"), ("H16_top","H64_top"),
                         ("H16_centroid","H64_top"), ("H64_top","H64_offset")]:
        if right in all_predictions and left in all_predictions:
            x,z = all_predictions[left], all_predictions[right]
            DATA["transitions"].append(dict(**header, a=left, b=right, **transition(x,z,y),
                recovered=n((x != r)&(z == r)), lost=n((x == r)&(z != r)), missed_both=n((x != r)&(z != r))))

def overlap(index, registry):
    prior, screen, current = set(),set(),set()
    for (stage,g,s,m),(ids,r) in registry.items():
        if stage == "screen":
            screen.update(ids)
        if stage != "audit" or m != "qwen15":
            continue
        ids_v, r_v = registry[stage,g,s,"vicuna7b"]
        check(ids == ids_v, "cross-backbone IDs")
        old = {(g,int(j)) for t in range(5) for j in index[g+"__s"+str(t)+"__test"]}
        DATA["overlap"].append(dict(graph=G[g], split=s, classes=len(np.unique(index[g+"__y"])),
            nodes=len(index[g+"__y"]), train=len(index[g+"__"+s+"__train"]),
            val=len(index[g+"__"+s+"__val"]),test=len(index[g+"__"+s+"__test"]), different_probes=n(r!=r_v),
            screen_overlap=len(screen & set(ids)), old_masks=len(old & set(ids))))
        if s == "s5":
            current.update(ids)
            prior.update(old)
    print("screen unique, split 5 unique, shared, in earlier masks:",
          len(screen),len(current),len(screen & current),len(prior & current))

def summaries():
    for table, label, keys in [
            ("ceilings","arm","size diagonal upper forced centroid nn excess"),
            ("metrics","rule","size agree correct changed fixed broken both_wrong_changed"),
            ("transitions","pair","changed fixed broken both_wrong_changed recovered lost missed_both")]:
        grouped = defaultdict(list)
        for x in DATA[table]:
            item = x[label] if label != "pair" else x["a"]+"->"+x["b"]
            grouped[x["stage"],item].append(x)
        for (stage,item), group in grouped.items():
            row = dict(stage=stage, item=item, cells=len(group))
            row.update({k:sum(x[k] for x in group) for k in keys.split()})
            if table == "metrics":
                row["cell_macro_f1"] = np.mean([x["macro_f1"] for x in group])
                row["cell_accuracy"] = np.mean([x["correct"]/x["size"] for x in group])
            DATA["summary_"+table].append(row)
    for model in ["Q","V"]:
        data = {(x["graph"],x["rule"]):100*x["correct"]/x["size"] for x in DATA["metrics"]
                if x["stage"]=="audit" and x["model"]==model and x["split"]=="s5"}
        for rule in ["top","centroid","nn"]:
            for arm in ["H16","Best16","Best64","H64","T2.0_16"]:
                for comparator in ["Same", "H16"]:
                    if arm == comparator:
                        continue
                    out = dict(model=model, rule=rule, arm=arm, baseline=comparator)
                    delta, left, right = [], [], []
                    for g in ["Actor","Amazon","PubMed","WikiCS"]:
                        left.append(data[g,arm+"_"+rule])
                        options = ["Same0","Same1"] if comparator == "Same" else [comparator]
                        right.append(float(np.mean([data[g,i+"_"+rule] for i in options])))
                        delta.append(left[-1]-right[-1])
                        out[g] = delta[-1]
                    DATA["contrasts"].append(dict(**out, arm_pct=np.mean(left), base_pct=np.mean(right),
                                                 mean_pp=np.mean(delta), sign_flip=sign_p(delta)))

def history():
    suite = rows(ROOT/"paper3_r6_primary.jsonl")
    cells = defaultdict(dict)
    for a in suite:
        key = a["dataset"],a["config"]["model_tag"],a["split_id"]
        arm = a["arm"]
        check(arm not in cells[key], "replicated record")
        cells[key][arm] = a["primary_metric"]
        cells[key]["probe"] = a["config"]["egosep_probe_test_prim"]
    check(len(cells)==135 and all(len(d)==6 for d in cells.values()), "incomplete historical data")
    for g in sorted({k[0] for k in cells}):
        gs = [r for r in suite if r["dataset"] == g]
        sub = [d for k,d in cells.items() if k[0] == g]
        DATA["history"].append(dict(graph=g, metric=gs[0]["metric_name"], cells=len(sub),
            probe_gt_gspo=sum(d["probe"]>d["gspo_nsr"] for d in sub),
            probe_gt_all=sum(d["probe"]>max(v for k,v in d.items() if k!="probe") for d in sub),
            **{k:np.mean([d[k] for d in sub]) for k in sub[0]}))
    matched = rows(ROOT/"supp"/"rev_matched_suite.jsonl")
    for arm in sorted({a["arm"] for a in matched}):
        rec = [a for a in matched if a["arm"] == arm]
        d = {g:np.mean([x["primary_metric"] for x in rec if x["dataset"]==g])
             for g in ("actor","cora","pubmed","tolokers")}
        DATA["matched"].append(dict(arm=arm, rows=len(rec), **d,
                                     acc3=np.mean([d[g] for g in ("actor","cora","pubmed")])))
    for arm in sorted({x["arm"] for x in suite}):
        rec = [x for x in suite if x["arm"] == arm]
        diff = [abs(x["config"]["selected_val_metric"]-x["val_primary_metric"]) for x in rec
                if x["config"].get("selected_val_metric") is not None]
        DATA["selection_history"].append(dict(arm=arm, pairs=len(diff),
            changed=sum(d>1e-10 for d in diff), max_abs=max(diff,default=0.0)))
    for arm in ("ce_baseline","frozen_base","gspo_no_nsr","unnorm_ppo"):
        d = [x["gspo_nsr"]-x[arm] for x in DATA["history"]]
        DATA["history_contrasts"].append(dict(baseline=arm, difference=np.mean(d), sign_flip=sign_p(d)))

def csv_bytes(group):
    f = io.StringIO()
    writer = csv.DictWriter(f, list(group[0]), lineterminator="\n")
    writer.writeheader()
    for r in group:
        writer.writerow({k:format(v,".10f") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    return f.getvalue().encode("utf8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="write derived CSVs to an empty output folder")
    args = parser.parse_args()
    audit_inputs()
    ledger = { (r["model_tag"],r["dataset"],"s"+str(r["split_id"])):r
              for f in sorted(V.glob("blind_confirm_*.jsonl")) for r in rows(f)}
    registry = {}
    with np.load(V/"verified_split_indices_v20.npz",allow_pickle=False) as index:
        for f in sorted(V.glob("*node_scores/*.npz"), key=lambda p:(not p.parent.name.startswith("screen"),p.name)):
            evaluate(f,index,ledger,registry)
        check(len(registry)==20 and len(ledger)==12, "expected 8 screen, 2 control, 10 audit")
        overlap(index,registry)
    audit_totals()
    summaries()
    history()
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        check(not any(args.out.iterdir()), "supply an empty folder")
    for key,group in DATA.items():
        content = csv_bytes(group)
        if args.out:
            (args.out/(key+".csv")).write_bytes(content)
        else:
            stored = (HERE/"derived"/(key+".csv")).read_bytes().replace(b"\r\n",b"\n")
            check(content==stored,"replay mismatch in "+key)
    print(len(DATA), "CSVs", "written" if args.out else "reproduced")
    for x in DATA["summary_ceilings"]:
        if x["stage"]=="audit" and x["item"] in ("H16","H64"):
            print(x)

if __name__ == "__main__":
    main()
