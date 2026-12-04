import itertools,unittest,sys,tempfile,gzip
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from search import instance,objective
from search_v4 import solve_anytime,root_cuts
from carmen_input import iter_flaser,information
class TestsV4(unittest.TestCase):
    def test_certificates(self):
        for i in range(50):
            n=7+i%5;k=1+i%n;A,I,J,g=instance(82701+i,n);ss=np.array(list(itertools.combinations(range(n),k)));opt=objective(ss,A,I,J,g).min()
            for m in ['v3_bounds','v4']:
                v,s,d=solve_anytime(A,I,J,g,k,seconds=1,mode=m)
                self.assertEqual(d['status'],'certified_tolerance');self.assertLessEqual(d['lower_bound'],opt+1e-12);np.testing.assert_allclose(v,opt,rtol=1e-7,atol=1e-12)
    def test_timeout_and_memory(self):
        for i in range(20):
            A,I,J,g=instance(9821+i,12);k=5;ss=np.array(list(itertools.combinations(range(12),k)));opt=objective(ss,A,I,J,g).min()
            for t,cap in [(1e-6,100),(1.,3)]:
                for m in ['v3_bounds','v4']:
                    v,s,d=solve_anytime(A,I,J,g,k,seconds=t,mode=m,max_frontier=cap);self.assertLessEqual(d['lower_bound'],opt+1e-12);self.assertGreaterEqual(v,opt-1e-12);self.assertAlmostEqual(v,objective(s[None],A,I,J,g)[0],places=12)
    def test_carmen_parser(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'sample.log.gz';r=np.full(181,2.)
            with gzip.open(p,'wt') as f:f.write('FLASER 181 '+' '.join(map(str,r))+' 0 0 0 0 0 0 0 host 0\n')
            _,x,valid=next(iter_flaser(p));A,I,J,g=information(x,valid,24);self.assertEqual(len(A),24);self.assertTrue((np.linalg.eigvalsh(A)>-1e-8).all())
if __name__=='__main__':unittest.main()
