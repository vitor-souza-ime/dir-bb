"""Recompute feasibility/objective from archived matrices and check numerical bounds."""
import sys,csv,json
from pathlib import Path
import numpy as np
from search import objective
from paper_benchmark import METHODS,verify_case

def main(path):
 p=Path(path);rows=list(csv.DictReader((p/'runs.csv').open(encoding='utf-8')));instances=list(csv.DictReader((p/'instances.csv').open(encoding='utf-8')));cfg=json.loads((p/'config.json').read_text());assert len(rows)==cfg['runs'] and len(instances)==cfg['instances'];assert len({r['case'] for r in instances})==len(instances)
 checks=0
 for i in instances:
  a=np.load(p/i['matrix'],allow_pickle=False);A,I,J,g,k=[a[x] for x in ('A','I','J','g','k')];k=int(k);assert len(A)==int(i['n']) and k==int(i['k']);assert np.min(np.linalg.eigvalsh(I))>0 and np.min(np.linalg.eigvalsh(A))>=-1e-8
  for rep in range(cfg['protocol']['repeats']):
   rr=[r.copy() for r in rows if r['case']==i['case'] and int(r['rep'])==rep];assert sorted(r['method'] for r in rr)==sorted(METHODS)
   for r in rr:
    s=np.array(json.loads(r['subset']),int);assert len(s)==k and len(set(s))==k and min(s)>=0 and max(s)<len(A)
    for name in ('objective','lower_bound','relative_gap'):r[name]=float(r[name]);assert np.isfinite(r[name]);
    r['certified']=int(r['certified']);assert 0<=r['lower_bound']<=r['objective']+1e-12;np.testing.assert_allclose(r['objective'],objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12);checks+=1
   verify_case(rr)
 print('AUDIT_OK',len(instances),'instances',checks,'solutions')
if __name__=='__main__':main(sys.argv[1])
