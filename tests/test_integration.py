import sys,unittest,itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from benchmark import associate,compose,relative,register,groups,pick,directions,PRIOR,run_trial,validate_dataset
from scenes import NAMES,layout,commands,world
from collect_synthetic import scan
from search import objective,exact_batch

class IntegrationTests(unittest.TestCase):
    def test_se2(self):
        p=np.array([1.,2.,3.]);q=np.array([2.,-1.,-3.]);np.testing.assert_allclose(compose(p,relative(p,q)),q,atol=1e-12)
    def test_jacobian(self):
        points=np.array([[1.,.4],[2.,.5]]);pose=np.array([.1,.2,.15]);seg=np.array([[[-10,1],[10,1]]]);h,r,*_=associate(points,pose,seg)
        for i in range(3):
            d=np.eye(3)[i]*1e-6;_,rp,*_=associate(points,pose+d,seg);_,rm,*_=associate(points,pose-d,seg);np.testing.assert_allclose((rp-rm)/2e-6,h[:,i],atol=1e-7)
    def test_registration(self):
        for scene in NAMES:
            p=np.array(commands(scene,20)[3]);pts=np.array(scan(p,scene));prior=p+np.array([.1,-.08,.03]);est=register(pts,prior,np.array(layout(scene)).reshape(-1,2,2));self.assertLess(np.linalg.norm(est-p),.02)
    def test_exact_real_matrices(self):
        for scene in NAMES:
            p=np.array(commands(scene,20)[2]);pts=np.array(scan(p,scene));prior=p+[.05,-.03,.02];_,A,g=groups(pts,prior,np.array(layout(scene)).reshape(-1,2,2));k=5;J=directions(prior[2]);ss=np.array(list(itertools.combinations(range(len(A)),k)));v=objective(ss,A,PRIOR,J,g).min();self.assertAlmostEqual(v,pick('dir_bb',A,g,J,k)[1],places=10)
            self.assertEqual(len(exact_batch(A,PRIOR,J,g,len(A))[1]),len(A))
    def test_no_truth_leakage(self):
        scene='room';frames=[dict(command=p,truth=p.copy(),points=scan(np.array(p),scene)) for p in commands(scene,12)];data=dict(scene=scene,frames=frames,source='synthetic');_,a=run_trial(data,100,'sector_loss',['dir_bb']);
        for f in frames:f['truth'][0]+=10
        _,b=run_trial(data,100,'sector_loss',['dir_bb']);np.testing.assert_allclose([[s['x'],s['y'],s['yaw']] for s in a],[[s['x'],s['y'],s['yaw']] for s in b],atol=1e-12)
    def test_capture_contract(self):
        scene='room';frames=[dict(command=p,truth=p,points=scan(np.array(p),scene)) for p in commands(scene,12)];d=dict(scene=scene,frames=frames,source='synthetic');self.assertEqual(validate_dataset(d,'synthetic',scene)['frames'],12)
        with self.assertRaises(ValueError):validate_dataset(d,'webots',scene)
    def test_world_generation(self):
        for scene in NAMES:
            text=(ROOT/'worlds'/f'{scene}.wbt').read_text();self.assertEqual(text,world(scene));self.assertEqual(text.count('{'),text.count('}'));self.assertIn('Lidar {',text);self.assertIn('supervisor TRUE',text)
if __name__=='__main__':unittest.main(verbosity=2)
