"""Exact regression tests of the log and cost algorithms. No model calls."""
from fractions import Fraction as F
from pathlib import Path
from dataclasses import replace
import unittest
import importlib.util

src = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("audit_module",src/"audit.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
e = a.ed

class TestLog(unittest.TestCase):
    def setUp(self):
        # Fixed tie cases. 5 precedes 8 at equality, but would follow 1.
        self.s = {5:(0,0,-2,0),1:(-1,0,-1,0),3:(F(-1,2),F(-1,2),0,1),8:(0,0,-2,0)}
        self.ref = {u:2 for u in self.s}
        self.log = e.compress(self.s,self.ref,0,2)
    def test_prefix_id(self):
        self.assertEqual(set(self.log.kept),{5})
        hard,easy = e.endpoints(self.log)
        eps = F(1,17)
        self.assertEqual(hard[1][2],-2+eps)
        self.assertEqual(hard[8][2],-2)
        self.assertEqual(easy[1][2],-eps)
        self.assertEqual(easy[8][2],0)
    def test_rival_ties(self):
        hard,_ = e.endpoints(self.log)
        eps = F(1,17)
        self.assertEqual(hard[1][0],-eps)
        self.assertEqual(hard[3][:2],(-eps,-eps))
    def test_boundary_logs(self):
        full = e.compress(self.s,self.ref,0,4)
        self.assertEqual(e.endpoints(full),(self.s,self.s))
        only = e.compress({5:self.s[5]},{5:2},0,2)
        self.assertEqual(e.endpoints(only),({5:self.s[5]},{5:self.s[5]}))
        self.assertEqual(a.prices(self.log,3,0),(0,0,0))
    def test_bad_summary(self):
        bad = replace(self.log,visible={**self.log.visible,1:{0:F(0),3:F(-20)}})
        self.assertRaises(ValueError,e.endpoints,bad)
        self.assertRaises(ValueError,a.prices,self.log,-1,0)
        self.assertRaises(ValueError,e.compress,self.s,self.ref,0,6)
    def test_rational_scale(self):
        data = {0:(0,(F(0),F(1,5))),1:(1,(F(0),F(1,3)))}
        self.assertEqual(a.solver.solve(data,0)[0],0)
        data[0] = (0,(F(0),F(2,5)))
        self.assertIsNone(a.solver.solve(data,0))
    def test_budget_warning(self):
        scores = {0:(F(0),F(1)),1:(F(1),F(0))}
        log = e.compress(scores,{0:0,1:1},0,0)
        self.assertRaises(ValueError,a.prices,log,0,0)
    def test_threshold_depth(self):
        # The q=2 binary specialization of the depth counterexample.
        base = {1:(-10,0),2:(0,-1),3:(0,-1),
                4:(F(-1,2),0),5:(F(-1,3),0),6:(-12,0)}
        other = dict(base)
        other[6] = (-4,0)
        ref = {u:int(u>=4) for u in base}
        short = e.compress(base,ref,1,1)
        self.assertEqual(short,e.compress(other,ref,1,1))
        self.assertEqual(a.prices(short,1,1),(1,1,2))
        self.assertRaises(ValueError,a.affordable,short,1,1)
        self.assertEqual(a.affordable(e.compress(base,ref,2,0),1,1),(1,True))
        self.assertEqual(a.affordable(e.compress(other,ref,2,0),1,1),(1,False))
    def test_sharp_width(self):
        # k=2, q=3. At most q errors certify the optimum.
        # The three unrecorded last scores each incur one possible loss.
        fixed = {u:(-10,0) for u in (0,1)}
        fixed.update({u:(F(-1,2),0) for u in range(2,6)})
        refs = {u:int(u>=2) for u in range(9)}
        baseline = e.compress({**fixed,6:(-12,0),7:(-12,0),8:(-12,0)},refs,3,1)
        self.assertEqual(len(baseline.kept),6)
        for v in (0,1):
            self.assertEqual(a.prices(baseline,v,2),(2,2,5))
        for x in range(4):
            whole = {**fixed, **{u:(-4 if u<6+x else -12,0) for u in range(6,9)}}
            self.assertEqual(e.compress(whole,refs,3,1),baseline)
            for v in (0,1):
                lost, answer = a.solver.condition_on(a.with_ref(baseline,whole),v,0)
                self.assertEqual(len(lost),4+x)
                self.assertEqual(answer[0]-2,2+x)

    def test_token_mass(self):
        mass = a.local(src/"mass.py")
        self.assertRaises(ValueError,mass.verify_tokens,[(3,1),(3,1,7)])
        self.assertEqual(mass.mass_bound([F(-1,2)],[2]),F(2,5))
        n,h,node,peak=mass.certify(src/"observed/top4.json")
        self.assertEqual((n,h,node),(512,38,3962))
        self.assertLess(peak,F(4,5))

    def test_visible_only_witness(self):
        view = a.local(src/"visible.py")
        log = src/"observed/top4.json"
        n,h,c,d,p,lo,hi,ids = view.certificate(log)
        self.assertEqual((n,h,c,p,lo,hi,len(ids)),(38,9,82,0,89,117,28))
        self.assertEqual(d,F(2978537,33554432))
        self.assertEqual(view.certificate(src/"observed/rows.json")[5:7],(7,117))
        row = [(1166,"-467365/1048576")]
        self.assertEqual(view.certificate(log,row)[5:7],(89,116))
        self.assertRaises(ValueError,view.certificate,log,row+row)
        self.assertRaises(ValueError,view.certificate,log,[(1166,"1")])
        self.assertRaises(ValueError,view.certificate,log,[(431,"-1")])

    def test_fixed_logs(self):
        for name,lo in (("rows",7),("top4",89)):
            buf=(src/"observed"/(name+".json")).read_bytes()
            log=a.decode(buf)
            self.assertEqual(a.encode(log),buf)
            self.assertEqual(a.prices(log,431,0),(2,lo,117))
            self.assertEqual(a.prices(log,19131,2),(2,0,0))
            self.assertEqual(a.prices(log,21775,2),(2,0,0))
    def test_cap_is_not_an_answer(self):
        data={u:tuple(map(F,row)) for u,row in enumerate(((0,1,-5),(-5,0,1),(1,-5,0)))}
        log=e.compress(data,{u:u for u in data},1,2)
        k,miss,_=a.setup(log)[0]
        self.assertEqual(k,1)
        self.assertRaises(ValueError,a.prices,log,miss[0],0)
        self.assertEqual(a.prices(log,miss[0],1),(1,0,0))

if __name__=="__main__":
    unittest.main(verbosity=2)
