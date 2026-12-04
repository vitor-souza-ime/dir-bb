"""Optional independent solver supplement; never reruns the main benchmark."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,datetime,importlib.util,json,platform,sys,zipfile
from pathlib import Path
import numpy as np
import scipy
from final_benchmark import ROOT,assert_core,choose,checkpoint,csv_write,json_read,atomic_json,digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'results'/'final_paper');p.add_argument('--out',type=Path,default=ROOT/'results'/'conic_supplement');a=p.parse_args();assert_core()
    if importlib.util.find_spec('pyscipopt') is None:p.error('SCIP not installed. Run INSTALL_CONIC.cmd first.')
    import pyscipopt
    c=json_read(a.input/'completion.json');protocol=json_read(a.input/'protocol.json')
    if c['status']!='completed_three_dataset_protocol':raise RuntimeError('Complete the three-dataset paper profile before the conic supplement.')
    rr=json_read(a.input/'instances.json');a.out.mkdir(parents=True,exist_ok=True)
    sig=dict(input_manifest_sha256=digest(a.input/'instances.json'),code={f.name:digest(f) for f in sorted(ROOT.glob('*.py'))},python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pyscipopt=pyscipopt.__version__,seconds=protocol['seconds'])
    if (a.out/'protocol.json').exists():assert json_read(a.out/'protocol.json')==sig
    else:atomic_json(a.out/'protocol.json',sig)
    selected=choose(rr,1,sizes=(24,48,64),ks=(6,));results=[]
    # Copy only the selected matrices into this supplement; use identical case identities.
    for i,m in enumerate(selected):
        p=a.out/m['matrix'];p.parent.mkdir(exist_ok=True);raw=(a.input/m['matrix']).read_bytes()
        if not p.exists():p.write_bytes(raw)
        assert digest(p)==m['matrix_sha256']
        results.extend(checkpoint(a.out,'conic',i,m,('DIR-BB','MILP-OA-LP','MISOCP-SCIP'),protocol['seconds']))
    csv_write(a.out/'conic_runs.csv',results);csv_write(a.out/'instances.csv',selected)
    from collections import defaultdict
    groups=defaultdict(list)
    for r in results:groups[r['source'],r['nominal_blocks'],r['method']].append(r)
    summary=[]
    for (src,nb,m),rs in sorted(groups.items()):summary.append(dict(source=src,nominal_blocks=nb,method=m,runs=len(rs),certified=sum(r['certified'] for r in rs),mean_gap_pct=100*float(np.mean([r['gap'] for r in rs])),median_ms=1000*float(np.median([r['elapsed_s'] for r in rs])),mean_objective_excess_pct=100*float(np.mean([r['excess'] for r in rs]))))
    csv_write(a.out/'table_conic.csv',summary)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,src in zip(axes,sorted({r['source'] for r in summary})):
        for m in ('DIR-BB','MILP-OA-LP','MISOCP-SCIP'):
            d=[r for r in summary if r['source']==src and r['method']==m];ax.plot([r['nominal_blocks'] for r in d],[r['mean_gap_pct'] for r in d],marker='o',label=m)
        ax.set(title=src,xlabel='Nominal blocks',ylabel='Mean gap (%)');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(a.out/'conic_comparison.png',dpi=300);fig.savefig(a.out/'conic_comparison.svg');plt.close(fig)
    atomic_json(a.out/'completion.json',dict(status='completed_conic_supplement',cases=len(selected),runs=len(results),backend='PySCIPOpt/SCIP',numeric_certificates=True))
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');z=ROOT/f'validation_dirbb_conic_{stamp}.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as arc:
        for f in sorted(a.out.rglob('*')):
            if f.is_file() and f.suffix!='.tmp':arc.write(f,f.relative_to(a.out))
        for f in sorted(ROOT.glob('*.py')):arc.write(f,'code/'+f.name)
    with zipfile.ZipFile(z) as arc:assert arc.testzip() is None
    print('CONIC_SUPPLEMENT_OK',z,flush=True)
if __name__=='__main__':main()
