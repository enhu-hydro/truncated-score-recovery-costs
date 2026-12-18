"""Small deterministic checks for derive.py and check.py. No external dependencies."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from copy import deepcopy
import importlib.util
import unittest
import random

def local(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
d=local("derive")
v=local("check")

def data(rows):
    return {i:(t,tuple(F(x) for x in s)) for i,(t,s) in enumerate(rows)}

class TestProof(unittest.TestCase):
    def test_empty_target_class(self):
        x=data([(0,(-8,-1,-2)),(0,(-5,-4,-3))])
        self.assertEqual(d.solve(x,0)[0],0)
    def test_cyclic_without_two_cycle(self):
        # For each target its preferred competitor is one point ahead.
        x=data([(0,(0,1,-5)),(1,(-5,0,1)),(2,(1,-5,0))])
        self.assertIsNone(d.solve(x,0))
        self.assertEqual(d.solve(x,1)[0],1)
        for vtx in x:
            self.assertIsNotNone(d.solve({i:r for i,r in x.items() if i!=vtx},0))
    def test_equalities_only(self):
        # A zero-sum cycle can tie but cannot satisfy a common first-index policy.
        x=data([(0,(0,0)),(1,(0,0))])
        self.assertEqual(d.solve(x,1)[0],1)
    def test_disjoint_pairs(self):
        x=data([(0,(0,1,-5,-5)),(1,(1,0,-5,-5)),(2,(-5,-5,0,1)),(3,(-5,-5,1,0))])
        self.assertIsNone(d.solve(x,1))
        self.assertEqual(d.solve(x,2)[0],2)
    def test_brute_force(self):
        # Small bounded integer scores. With C<=3, shortest distances scaled
        # by C+1 lie in [-(C-1)*(2*(C+1)+1),0]. Independent brute-force grid.
        rng=random.Random(14061)
        for c in (2,3):
            span=(c-1)*(2*(c+1)+1)
            for _ in range(18):
                rows=[(rng.randrange(c),[rng.randrange(-1,2) for _ in range(c)]) for _ in range(5)]
                val=d.solve(data(rows),5)[0]
                def outputs(z):
                    b=(0,)+z
                    return tuple((i,j) for i,(t,s) in enumerate(rows)
                                 if (j:=max(range(c),key=lambda u:s[u]*(c+1)+b[u]))!=t)
                feasible=set(outputs(z) for z in product(range(-span,span+1),repeat=c-1))
                truth=min(map(len,feasible))
                self.assertEqual(val,truth)
                self.assertEqual({tuple(p.items()) for p in d.optimal_outputs(data(rows),5)},
                                 {u for u in feasible if len(u)==truth})
    def test_budget_prefix(self):
        # Many tied margins and at least one omitted node.
        x=data([(0,(0,-1,-4))]*6+[(1,(-1,0,-3))]*5+
               [(2,(-5,-1,0))]*4+[(1,(0,0,-3))])
        for k in range(3):
            z=d.prefix_rows(x,k)
            self.assertLess(len(z),len(x))
            self.assertLessEqual(len(z),6*(k+1))
            for b1,b2 in product(range(-7,8),repeat=2):
                b=(0,b1,b2)
                def err(group):
                    return {v for v,(t,s) in group.items()
                            if max(range(3),key=lambda j:s[j]+b[j])!=t}
                if len(err(z))<=k:self.assertEqual(err(z),err(x))
    def test_forcing_on_boundary(self):
        x=data([(1,(0,0))])
        D=d.distances(x,())
        self.assertEqual(d.force_gap(x[0][1],1,D),0)
        self.assertIsNone(d.force_gap(x[0][1],0,D))
    def test_joint_predictions(self):
        # Two identical omitted rows can share a winner but cannot disagree.
        rows=data([(0,(0,0,0)),(0,(0,0,0)),(1,(0,0,0)),(1,(0,0,0)),
                   (2,(0,0,0)),(2,(0,0,0))])
        found=list(d.optimal_outputs(rows,4))
        self.assertEqual(len(found),3)
        self.assertTrue(all(len(set(p.values()))==1 for p in found))
    def test_chain_without_direct_constraint(self):
        # Every matched row sets all outgoing edges. An indirect path is tighter.
        x=data([(0,(0,1,-5)),(1,(-5,0,1))])
        self.assertEqual(d.distances(x,())[0][2],-2)
    def test_more_than_one_output_for_a_single_omission(self):
        # Classes 0 and 1 can both win on row 2. The high retained
        # margins keep the reference rows feasible each way.
        x=data([(0,(0,-5,1)),(1,(-5,0,1)),(2,(0,0,0))])
        self.assertEqual(list(d.optimal_outputs(x,1)),[{2:0},{2:1}])
    def test_possible_forced(self):
        # All viable individual predictions vs independent feasibility calls.
        x=data([(0,(0,1,-5)),(1,(-5,0,1))])
        D=d.distances(x,())
        for s in product(range(-2,3),repeat=3):
            possible=set()
            for i in range(3):
                if d.solve(x|{2:(i,tuple(map(F,s)))},0):possible.add(i)
            for i in range(3):
                ok=all(i==j or D[j][i] is None or s[i]-s[j]+D[j][i]>0 for j in range(3))
                self.assertEqual(i in possible,ok)
                margin=d.force_gap(s,i,D)
                self.assertEqual(possible=={i},margin is not None and margin>=0)
    def test_required(self):
        # Keeping one particular row can require many errors elsewhere.
        x=data([(1,(1,0))]+[(0,(0,0))]*4)
        self.assertEqual(d.solve(x,4)[0],1)
        self.assertIsNone(d.solve(x,3,required=[0]))
        self.assertEqual(d.solve(x,4,required=[0])[0],4)
        self.assertIsNone(d.solve(x,5,required=[0,1]))
        self.assertRaises(ValueError,d.solve,x,4,required=[55])
    def test_constrained_long_cycle(self):
        x=data([(0,(0,1,-5)),(1,(-5,0,1)),(2,(1,-5,0))])
        self.assertEqual(d.condition_on(x,0,0),([],None))
        pair,ans=d.condition_on(x,0,1)
        self.assertEqual((pair,ans[0]),([],1))
        self.assertNotIn(0,ans[1])
        self.assertRaises(ValueError,d.condition_on,x,6,1)
    def test_constrained_pair_bound(self):
        x=data([(1,(1,0))]+[(0,(0,0))]*4)
        pair,ans=d.condition_on(x,0,0)
        self.assertEqual(pair,[1,2,3,4])
        self.assertEqual((ans[0],ans[1]),(4,pair))
        for row in x:
            self.assertEqual(d.condition_on(x,row,4)[1][0],d.solve(x,5,[row])[0])
    def test_archive(self):
        cert,records=v.load()
        checked=v.check(cert,records,False)
        xx=d.inputs(v.HERE/"records.csv")
        self.assertEqual(len(xx),10)
        self.assertEqual(sum(d.solve(rows,2)[0] for rows in xx.values()),2)
        self.assertGreater(min(row[-1] for row in checked),0.002)
        x=xx['Q-Amazon-s5']
        conflict,req=d.condition_on(x,431,0)
        self.assertEqual((len(conflict),len(x)-req[0]),(114,398))
        self.assertEqual(d.condition_on(x,19131,2)[1][0],2)
    def test_corrupt_witness(self):
        cert,records=v.load()
        alt=deepcopy(cert)
        alt['cases']['Q-Amazon-s5']['disjoint_conflicts'][1][0]=431
        with self.assertRaises(ValueError):v.check(alt,records,False)
        alt=deepcopy(cert)
        alt['cases']['Q-Cora-s4']['bias_numerators']=[0]*7
        with self.assertRaises(ValueError):v.check(alt,records,False)

if __name__=="__main__":unittest.main(verbosity=2)

