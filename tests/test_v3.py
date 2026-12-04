import unittest,sys,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from search import instance,objective,exact_batch
from search_v3 import solve

class V3Tests(unittest.TestCase):
 def test_exhaustive(self):
  for i in range(80):
   n=7+i%6;k=1+i%n;A,I,J,g=instance(6100+i,n);ss=np.array(list(itertools.combinations(range(n),k)));true=objective(ss,A,I,J,g).min()
   for mode in ['fast','joint']:
    v,s,_=solve(A,I,J,g,k,mode);np.testing.assert_allclose(v,true,rtol=1e-9,atol=1e-12);np.testing.assert_allclose(v,objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12)
 def test_zero_blocks_ties(self):
  A=np.zeros((8,3,3));I=np.eye(3);J=np.eye(3);g=np.arange(8)%4
  v,s,_=solve(A,I,J,g,3);self.assertEqual(len(s),3);self.assertAlmostEqual(v,1.)
 def test_warm_start(self):
  A,I,J,g=instance(63,12);v,s,_=solve(A,I,J,g,6);v2,s2,_=solve(A,I,J,g,6,seed_set=s);self.assertAlmostEqual(v,v2,places=12)
 def test_joint_bound(self):
  rng=np.random.default_rng(773)
  for i in range(120):
   n=9;A,I,J,g=instance(7000+i,n);F=max(g)+1;blocks=A[None]*(g[None,:]!=np.arange(F)[:,None])[...,None,None];fixed=np.array([0,1]);rem=np.arange(2,n);q=3;Ip=I+blocks[:,fixed].sum(1);V=np.einsum('fij,tj->fti',np.linalg.inv(Ip+q/len(rem)*blocks[:,rem].sum(1)),J);c=2*np.einsum('ti,fti->ft',J,V)-np.einsum('fti,fij,ftj->ft',V,Ip,V);G=np.einsum('fti,fnij,ftj->ftn',V,blocks[:,rem],V);w=rng.random(c.shape);w/=w.sum();gain=np.einsum('ft,ftn->n',w,G);lb=(w*c).sum()-np.sort(gain)[-q:].sum();sets=np.array([np.r_[fixed,s] for s in itertools.combinations(rem,q)]);self.assertLessEqual(lb,objective(sets,A,I,J,g).min()+1e-12)
 def test_outer_approx(self):
  from outer_approx import solve_oa
  A,I,J,g=instance(991,8);ss=np.array(list(itertools.combinations(range(8),3)));v=objective(ss,A,I,J,g).min();w,s,meta=solve_oa(A,I,J,g,3,seconds=2.);self.assertLessEqual(meta['lower_bound'],v+1e-10);self.assertGreaterEqual(w,v-1e-10);self.assertAlmostEqual(w,v,places=10);self.assertEqual(meta['status'],'certified_tolerance')
if __name__=='__main__':unittest.main()
