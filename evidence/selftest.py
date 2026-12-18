"""Offline regression tests for archived-readout arithmetic, independent of model training."""
import importlib.util
import itertools
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().with_name("replay.py")
spec = importlib.util.spec_from_file_location("readout_audit", path)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

class AuditTest(unittest.TestCase):
    def test_optimum_by_complete_enumeration(self):
        # A three-label example with an empty column and a non-injective optimum.
        y = np.array([2,2,0,2,2,1])
        j = np.array([0,0,0,1,1,1])
        matrix, upper = r.audit_matrix(y,j,3)
        self.assertEqual(upper,4)
        self.assertEqual(upper,max(int((np.array(h)[j]==y).sum())
                                for h in itertools.product(range(3),repeat=3)))
        self.assertLess(max(int((np.array(h)[j]==y).sum())
                                for h in itertools.permutations(range(3))),upper)
        self.assertEqual(matrix[:,2].sum(),0)

    def test_two_output_bounds(self):
        # The best single choice is not necessarily the default winner.
        a = np.array([[1,8,0],[4,0,0],[3,2,0]])
        self.assertEqual(r.list_limit(a,1),12)
        self.assertEqual(r.list_limit(a,2),17)
        self.assertEqual(r.list_limit(a,3),18)
        pairs = list(itertools.combinations(range(3),2))
        best = max(sum(int(a[list(allowed),j].sum()) for j,allowed in enumerate(menu))
                   for menu in itertools.product(pairs,repeat=3))
        self.assertEqual(best,r.list_limit(a,2))
        with self.assertRaises(ValueError):
            r.list_limit(a,0)

    def test_archive_cross_counts(self):
        # Independently regroup by (condition,winner) using scalar predictions.
        import csv
        from collections import Counter,defaultdict
        raw = defaultdict(list)
        for path in sorted((r.V).glob("blind*node_scores/*.npz")):
            m,g,s=path.stem.split("__")[:3]
            if s=="s3":
                continue
            with np.load(path,allow_pickle=False) as a:
                key="cal_16__direct_hard_anchor"
                valid = a["val_scores__"+key].astype(float)
                scores = a["scores__"+key].astype(float)
                groups=defaultdict(list)
                for p,v in zip(a["val_scores__raw_probe"],valid):
                    groups[int(np.argmax(p))].append(v-v.mean())
                centers={i:np.mean(q,axis=0) for i,q in groups.items()}
                for idx,v,p,y in zip(a["test_node_ids"],scores,a["scores__raw_probe"],a["y_test"]):
                    j=int(np.argmax(v)); target=int(np.argmax(p))
                    k=min(sorted(centers),key=lambda c: np.linalg.norm(centers[c]-(v-v.mean())))
                    raw[m,g,j].append((target,k,int(y),int(idx)))
        totals=Counter()
        nodes=set()
        for (m,g,j),values in raw.items():
            ranks=Counter(t for t,k,y,i in values).most_common()
            u=ranks[0][0]
            totals["two"]+=sum(count for label,count in ranks[:2])
            totals["max_centroid_outputs"]=max(totals["max_centroid_outputs"],len(set(k for t,k,y,i in values)))
            for t,k,y,i in values:
                label=("both" if t==u else "nc_only") if t==k else ("name_only" if t==u else "neither")
                totals[label]+=1
                totals[label+"_true"]+=int(t==y)
                if label=="nc_only":
                    nodes.add((g,i))
        totals["unique_nc_only"]=len(nodes)
        with (r.HERE/"derived"/"paired_totals.csv").open(encoding="utf8") as f:
            expected,=csv.DictReader(f)
        for key,count in totals.items():
            self.assertEqual(count,int(expected[key]),key)
        self.assertEqual((totals["both"],totals["nc_only"],totals["name_only"],
                          totals["neither"],totals["two"]),(4755,347,7,11,5024))

    def test_partition_by_condition(self):
        z = np.zeros(3,dtype=int)
        a, first = r.audit_matrix(z,z,2)
        b, second = r.audit_matrix(1-z,z,2)
        self.assertEqual(first+second,6)
        self.assertEqual((a+b).max(axis=0).sum(),3)

    def test_equal_accuracy_can_hide_changes(self):
        y = np.array([0,1,2])
        a = np.array([0,0,0])
        b = np.array([1,1,1])
        self.assertEqual(r.transition(a,b,y),dict(changed=3,fixed=1,broken=1,both_wrong_changed=1))

    def test_row_shift_and_ties(self):
        x = np.array([[3.,1.,1.],[1.,3.,1.]])
        rv = np.array([2,0])
        out = r.decode(x,x,rv)
        for method in ["nn","centroid"]:
            np.testing.assert_array_equal(out[method],rv)
            np.testing.assert_array_equal(r.decode(x+np.array([[11.],[8.]]),x-3,rv)[method],rv)
        q = r.decode(np.ones((1,3)),np.ones((2,3)),rv)
        self.assertEqual(q["top"][0],0)
        self.assertEqual(q["centroid"][0],0)
        self.assertEqual(q["nn"][0],2)

    def test_sign_enumeration(self):
        self.assertEqual(r.sign_p([1,1,1,1]),.125)
        self.assertEqual(r.sign_p([0,0,0,2]),1.)

    def test_frozen_examples(self):
        file = r.V/"blind_node_scores"/"qwen15__cora__s4.npz"
        with np.load(file,allow_pickle=False) as a:
            v = "cal_16__direct_hard_anchor"
            target = a["scores__raw_probe"].argmax(1)
            scores = a["scores__"+v].astype(float)
            decoded = r.decode(scores,a["val_scores__"+v].astype(float),
                               a["val_scores__raw_probe"].argmax(1))
        table,u = r.audit_matrix(target,decoded["top"],7)
        self.assertEqual(tuple(table[:,3]),(0,73,0,82,0,0,65))
        self.assertEqual((u, r.n(target==decoded["centroid"]),r.n(target==decoded["nn"])),(374,502,512))

if __name__ == "__main__":
    unittest.main(verbosity=2)
