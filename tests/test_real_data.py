import gzip, itertools, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from real_data import DATASETS,SOURCES,parse_scan,inspect_log,sample,information,acquire,digest
from real_benchmark import execute,solve,check_group,METHODS
from search import objective

def fixture_line(kind='FLASER',n=361,phase=0):
    a=np.linspace(-np.pi/2,np.pi/2,n);r=3.5+.5*np.cos(5*a+phase)+.25*np.sin(3*a)
    rr=' '.join(f'{x:.7f}' for x in r)
    if kind=='FLASER':return f'FLASER {n} {rr} 0 0 0 0 0 0 0 host 0\n'
    return f'ROBOTLASER1 0 {-np.pi/2} {np.pi} {np.pi/(n-1)} 80 0.01 0 {n} {rr} 0 0 0 0 0 0 0 0 0 0 0 0 0 host 0\n'

def fixture_file(path,kind='FLASER'):
    with gzip.open(path,'wt') as f:
        f.write('# synthetic parser fixture; NOT real data\n')
        for i in range(8):f.write(fixture_line(kind,phase=i*.1))

class RealDataTests(unittest.TestCase):
    def test_formats(self):
        a=parse_scan(fixture_line());b=parse_scan(fixture_line('ROBOTLASER1'))
        np.testing.assert_allclose(a[1],b[1],atol=1e-12);self.assertEqual(a[0],'FLASER');self.assertEqual(b[0],'ROBOTLASER1')
        with self.assertRaises(ValueError):parse_scan('FLASER 999999999')
    def test_download_cache_and_sampling(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);src=p/'fixture.gz';fixture_file(src,'ROBOTLASER1');cache=p/'cache'
            with patch.dict(SOURCES,{'intel_lab':[SOURCES['intel_lab'][-1]]}), patch('urllib.request.urlopen',side_effect=lambda *a,**k:src.open('rb')):
                path,meta=acquire('intel_lab',cache)
            self.assertEqual(meta['source'],'downloaded_official_url');self.assertEqual(meta['sha256'],digest(src));self.assertEqual(meta['selected_stream'],'ROBOTLASER1')
            with patch('urllib.request.urlopen',side_effect=AssertionError('network should not be used')):_,m=acquire('intel_lab',cache,offline=True)
            self.assertEqual(m['source'],'cached_or_manual');self.assertEqual(len(list(sample(path,m,8))),8)
            self.assertFalse(list(cache.glob('*.part')))
    def test_invalid_log(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'invalid.gz';p.write_text('<html>Not found</html>');
            with self.assertRaises(ValueError):inspect_log(p)
    def test_geometry_and_exact(self):
        _,p,valid,_=parse_scan(fixture_line());A,I,J,g,blocks,sectors=information(p,valid,12)
        self.assertEqual(len(set(g)),4);self.assertEqual(blocks.shape,(len(A),2));self.assertGreaterEqual(np.linalg.eigvalsh(A).min(),-1e-8)
        k=3;exact=objective(np.array(list(itertools.combinations(range(len(A)),k))),A,I,J,g).min();rows=[]
        for m in METHODS:
            r=solve(m,A,I,J,g,k,2.);rows.append(r);self.assertLessEqual(r['lower_bound'],exact+1e-10)
            if m!='Robust Greedy':self.assertAlmostEqual(r['objective'],exact,places=10)
        check_group(rows)
    def test_end_to_end_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);f=p/'fixture.gz';fixture_file(f);stats,kind=inspect_log(f)
            meta=dict(dataset='TEST_FIXTURE_NOT_REAL',selected_stream=kind,sha256=digest(f),**stats)
            out=p/'out';cfg=execute(out,[(f,meta)],1,[12],[3],1,.5,fixture=True)
            self.assertEqual(cfg['status'],'fixture_only');self.assertEqual(cfg['runs'],4);self.assertEqual(cfg['audited_solutions'],4)
            self.assertTrue((out/'summary.csv').exists());self.assertTrue((out/'TEST_FIXTURE_NOT_REAL_raw_scan_selection.png').exists())
if __name__=='__main__':unittest.main()
