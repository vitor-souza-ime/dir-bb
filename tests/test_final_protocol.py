"""Controlled ablation and final benchmark invariants."""
import itertools,unittest,tempfile,importlib.util,hashlib
from pathlib import Path
import numpy as np
from search import instance,objective
from search_v4 import solve_anytime
from ablation import solve_ablation,VARIANTS
from independent_conic import witness,solve_conic
from final_benchmark import exhaustive,nominal,real_archive_scans,REF,assert_core,checkpoint,read_matrix,atomic_json
from real_data import verify_blob,GIT_BLOBS
from unittest.mock import patch

class FinalProtocolTests(unittest.TestCase):
    def test_frozen_core(self):assert_core()
    def test_ablations_exact_and_caps(self):
        for seed in range(8):
            A,I,J,g=instance(8900+seed,10);k=4;opt,s,_=exhaustive(A,I,J,g,k)
            v,_,st=solve_anytime(A,I,J,g,k,seconds=3.)
            for variant in VARIANTS:
                vv,ss,d=solve_ablation(A,I,J,g,k,seconds=3.,variant=variant)
                self.assertEqual(d['status'],'certified_tolerance');np.testing.assert_allclose(vv,opt,rtol=2e-7,atol=1e-12);self.assertLessEqual(d['lower_bound'],opt+1e-12)
                if variant==VARIANTS[0]:
                    for key in ('nodes','leaves','heuristic_evals','peak_frontier','lp_iterations'):self.assertEqual(d[key],st[key])
                for sec,cap in [(1e-8,100),(1.,2)]:
                    v0,s0,d0=solve_ablation(A,I,J,g,k,seconds=sec,variant=variant,max_frontier=cap)
                    self.assertLessEqual(d0['lower_bound'],opt+1e-12);self.assertGreaterEqual(v0,opt-1e-12)
    def test_conic_witness(self):
        for seed in range(10):
            A,I,J,g=instance(4500+seed,12);s=np.arange(5);B,res=witness(A,I,J,g,s)
            for f,j,u,val in res:
                np.testing.assert_allclose(sum((B[i]@v for i,v in u.items()),np.zeros(3)),j,atol=1e-9)
                M=I+A[s[g[s]!=f]].sum(0);np.testing.assert_allclose(val,j@np.linalg.solve(M,j),rtol=1e-9,atol=1e-12)
    @unittest.skipUnless(importlib.util.find_spec('pyscipopt'),'optional SCIP not installed')
    def test_scip_small(self):
        A,I,J,g=instance(754,7);k=3;opt,_,_=exhaustive(A,I,J,g,k);v,s,st=solve_conic(A,I,J,g,k,seconds=10)
        self.assertLessEqual(st['lower_bound'],opt+max(1e-12,1e-7*opt));self.assertGreaterEqual(v,opt-1e-12)
        if st['status']=='certified_tolerance':np.testing.assert_allclose(v,opt,rtol=2e-7,atol=1e-12)
    def test_nominal(self):
        A,I,J,g=instance(88,12);v,s,st=nominal(A,I,J,g,4);self.assertEqual(len(set(s)),4);self.assertAlmostEqual(v,objective(s[None],A,I,J,g)[0]);self.assertEqual(st['status'],'heuristic')
    @unittest.skipUnless(REF.is_file(),'private prior archive not distributed in public GitHub repository')
    def test_real_archive(self):
        d=real_archive_scans(REF,['intel_lab','freiburg_079']);self.assertEqual({k:len(v[1]) for k,v in d.items()},{'intel_lab':12,'freiburg_079':12})
    def test_blob_checksum(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x';raw=b'FLASER test\n';p.write_bytes(raw);h=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
            with patch.dict(GIT_BLOBS,{'test':h}):
                self.assertEqual(verify_blob(p,'test'),h);p.write_bytes(b'wrong');self.assertRaises(ValueError,verify_blob,p,'test')
    def test_checkpoint_resume(self):
        from real_data import digest
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);A,I,J,g=instance(77,10);p=out/'m.npz';np.savez(p,A=A,I=I,J=J,g=g,k=4);m=dict(case='fixture',matrix='m.npz',matrix_sha256=digest(p),k=4)
            rows=checkpoint(out,'test',0,m,('DIR-BB','Robust Greedy'),1.);again=checkpoint(out,'test',0,m,('DIR-BB','Robust Greedy'),1.);self.assertEqual(rows,again)
            with self.assertRaises(AssertionError):checkpoint(out,'test',0,m,('DIR-BB','Robust Greedy'),2.)
if __name__=='__main__':unittest.main()
