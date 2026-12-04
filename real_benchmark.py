"""Reproducible real-scan geometry optimization; preserves the frozen DIR-BB solver."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,datetime,hashlib,json,platform,sys,time,zipfile
from pathlib import Path
import numpy as np
import scipy
from real_data import DATASETS,DEFAULT_DATASETS,acquire,sample,information,digest
from search import objective,exact_batch
from search_v4 import solve_anytime
from outer_approx import solve_oa
from strengthened_oa import solve_strong_oa
ROOT=Path(__file__).resolve().parent
METHODS=('Robust Greedy','MILP-OA','MILP-OA-LP','DIR-BB')

def write(path,rows,fields=None):
    if not rows and fields is None:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def solve(method,A,I,J,g,k,seconds):
    t=time.perf_counter()
    if method=='DIR-BB':v,s,st=solve_anytime(A,I,J,g,k,seconds=seconds,mode='v4')
    elif method=='MILP-OA':v,s,st=solve_oa(A,I,J,g,k,seconds=seconds)
    elif method=='MILP-OA-LP':v,s,st=solve_strong_oa(A,I,J,g,k,seconds=seconds)
    elif method=='Robust Greedy':v,s,st=exact_batch(A,I,J,g,k,'greedy');st.update(lower_bound=0.,status='heuristic')
    else:raise ValueError(method)
    elapsed=time.perf_counter()-t;v=float(v);L=float(st['lower_bound']);s=np.asarray(s,int)
    if len(s)!=k or len(set(s))!=k or min(s)<0 or max(s)>=len(A):raise AssertionError('invalid selection')
    np.testing.assert_allclose(v,objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12)
    if not np.isfinite(v) or not np.isfinite(L) or not 0<=L<=v+1e-12:raise AssertionError('invalid bound')
    gap=max(0.,v-L)/max(v,1e-15);status=st['status'];cert=bool(status=='certified_tolerance' and gap<=1e-7+1e-12)
    return dict(method=method,objective=v,lower_bound=L,gap=gap if method!='Robust Greedy' else '',certified=int(cert),status=status,elapsed_s=elapsed,budget_s=seconds if method!='Robust Greedy' else '',overrun_s=max(0.,elapsed-seconds) if method!='Robust Greedy' else '',nodes=st.get('nodes',''),peak_frontier=st.get('peak_frontier',''),lp_iterations=st.get('lp_iterations',''),oa_iterations=st.get('iterations',''),subset=json.dumps(s.tolist()))

def check_group(rows):
    best=min(r['objective'] for r in rows);low=max(r['lower_bound'] for r in rows)
    if low>best+max(1e-12,1e-7*best):raise AssertionError('inconsistent lower bound')
    for r in rows:
        if r['certified'] and r['objective']>best+max(1e-12,2e-7*best):raise AssertionError('certified solution contradicts feasible value')
        r.update(best_observed=best,excess=max(0.,r['objective']-best)/best,shared_lower_bound=low)

def audit(out,rows,instances,repeats):
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in rows:grouped[r['case'],r['rep']].append(r)
    assert len(rows)==len(instances)*repeats*len(METHODS)
    for m in instances:
        f=out/m['matrix'];assert digest(f)==m['matrix_sha256']
        with np.load(f,allow_pickle=False) as z:A,I,J,g,k=[z[x] for x in ('A','I','J','g','k')];k=int(k)
        assert len(A)==m['n'] and k==m['k'] and np.linalg.eigvalsh(I).min()>0 and np.linalg.eigvalsh(A).min()>=-1e-8
        for rep in range(repeats):
            rr=grouped[m['case'],rep];assert sorted(r['method'] for r in rr)==sorted(METHODS)
            for r in rr:
                s=np.array(json.loads(r['subset']),int);assert len(s)==k and len(set(s))==k and min(s)>=0 and max(s)<len(A)
                np.testing.assert_allclose(r['objective'],objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12)
            check_group(rr)
    return len(rows)

def summarize(out,rows):
    res=[];paired=[]
    for dataset,nb,k in sorted({(r['dataset'],r['nominal_blocks'],r['k']) for r in rows}):
        d=[r for r in rows if (r['dataset'],r['nominal_blocks'],r['k'])==(dataset,nb,k)]
        ix={(r['case'],r['rep'],r['method']):r for r in d}
        for m in METHODS:
            a=[r for r in d if r['method']==m];gaps=[r['gap'] for r in a if r['gap']!=''];elapsed=[r['elapsed_s'] for r in a]
            res.append(dict(dataset=dataset,nominal_blocks=nb,k=k,method=m,cases=len({r['case'] for r in a}),runs=len(a),mean_actual_blocks=float(np.mean([r['n'] for r in a])),min_actual_blocks=min(r['n'] for r in a),max_actual_blocks=max(r['n'] for r in a),mean_gap_pct=100*float(np.mean(gaps)) if gaps else '',median_gap_pct=100*float(np.median(gaps)) if gaps else '',certified_runs=sum(r['certified'] for r in a),mean_excess_pct=100*float(np.mean([r['excess'] for r in a])),mean_ms=1000*float(np.mean(elapsed)),median_ms=1000*float(np.median(elapsed)),frontier_limits=sum(r['status']=='frontier_limit' for r in a),time_overruns=sum(r['overrun_s']!='' and r['overrun_s']>.05 for r in a)))
        for m in METHODS[:-1]:
            bycase={}
            for a in d:
                if a['method']!='DIR-BB':continue
                b=ix[a['case'],a['rep'],m];bycase.setdefault(a['case'],[]).append((b['gap']-a['gap'] if b['gap']!='' else np.nan,(b['objective']-a['objective'])/b['objective']))
            z=np.array([np.median(v,axis=0) for v in bycase.values()]);g=z[:,0];q=z[:,1]
            paired.append(dict(dataset=dataset,nominal_blocks=nb,k=k,comparator=m,cases=len(z),mean_gap_improvement_pp=100*float(g.mean()) if np.isfinite(g).all() else '',gap_wins=int((g>1e-9).sum()) if np.isfinite(g).all() else '',gap_losses=int((g< -1e-9).sum()) if np.isfinite(g).all() else '',mean_relative_objective_improvement_pct=100*float(q.mean()),objective_wins=int((q>1e-9).sum()),objective_losses=int((q< -1e-9).sum())))
    write(out/'summary.csv',res);write(out/'paired_summary.csv',paired)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for dataset,k in sorted({(r['dataset'],r['k']) for r in res}):
        a=[r for r in res if r['dataset']==dataset and r['k']==k]
        for metric,label in [('mean_gap_pct','Mean certificate gap (%)'),('mean_excess_pct','Mean excess over best observed (%)'),('median_ms','Median runtime (ms)')]:
            fig,ax=plt.subplots(figsize=(6.4,4.2))
            for m in METHODS:
                b=sorted([r for r in a if r['method']==m and r[metric]!=''],key=lambda r:r['nominal_blocks']);
                if b:ax.plot([r['nominal_blocks'] for r in b],[r[metric] for r in b],marker='o',label=m)
            ax.set(xlabel='Nominal angular bins (actual count in CSV)',ylabel=label,title=f'{dataset}, k={k}');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{dataset}_k{k}_{metric}.png',dpi=300);fig.savefig(out/f'{dataset}_k{k}_{metric}.svg');plt.close(fig)

def scan_figure(out,dataset,p,valid,blocks,subset,g,nb,k):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.5,5));ax.scatter(*p[valid].T,s=4,c='0.7',label='Raw valid returns');sel=blocks[subset].ravel();ax.scatter(*p[sel].T,s=17,c=np.repeat(g[subset],2),cmap='tab10',vmin=0,vmax=9,label='DIR-BB selected returns');ax.scatter([0],[0],marker='^',c='black',label='Sensor');ax.set(aspect='equal',xlabel='Sensor x (m)',ylabel='Sensor y (m)',title=f'{dataset}: {nb} bins, k={k}');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{dataset}_raw_scan_selection.png',dpi=300);fig.savefig(out/f'{dataset}_raw_scan_selection.svg');plt.close(fig)

def execute(out,entries,frames,sizes,budgets,repeats,seconds,fixture=False):
    out.mkdir(parents=True,exist_ok=False);(out/'matrices').mkdir();(out/'scans').mkdir();rows=[];instances=[];skips=[];pictured=set();attempted=0
    (out/'datasets.json').write_text(json.dumps([m for _,m in entries],indent=2),encoding='utf-8')
    for path,meta in entries:
        dataset=meta['dataset'];count=0
        for ix,ln,p,valid,angles in sample(path,meta,frames):
            count+=1;scanfile=f'scans/{dataset}_{ln}.npz';np.savez_compressed(out/scanfile,points=p,valid=valid,angles=angles,line=ln,record_index=ix)
            for nb in sizes:
                A,I,J,g,blocks,sectors=information(p,valid,nb)
                for k in budgets:
                    attempted+=1;case=f'{dataset}:{ln}:{nb}:{k}';base=dict(dataset=dataset,case=case,line=ln,record_index=ix,nominal_blocks=nb,n=len(A),k=k,valid_beams=int(valid.sum()),failure_groups=len(set(g)),scan=scanfile,raw_sha256=meta['sha256'])
                    # Require all four sectors represented; archive every rejected case.
                    if len(A)<k or len(set(g))!=4:
                        skips.append(dict(base,reason='insufficient blocks or missing failure sector'));continue
                    matrix=f'matrices/{len(instances):05d}.npz';np.savez_compressed(out/matrix,A=A,I=I,J=J,g=g,k=k,blocks=blocks,angular_bins=sectors);record=dict(base,matrix=matrix,matrix_sha256=digest(out/matrix));instances.append(record)
                    for rep in range(repeats):
                        order=np.random.default_rng(84921+len(instances)*101+rep).permutation(METHODS);rr=[]
                        for m in order:rr.append(dict(base,rep=rep,**solve(m,A,I,J,g,k,seconds)))
                        check_group(rr);rows.extend(rr);write(out/'runs.csv',rows)
                        if dataset not in pictured:
                            s=np.asarray(json.loads(next(r['subset'] for r in rr if r['method']=='DIR-BB')),int);scan_figure(out,dataset,p,valid,blocks,s,g,nb,k);pictured.add(dataset)
                    print(case,[(r['method'],round(100*r['gap'],2) if r['gap']!='' else None,r['status']) for r in rr],flush=True)
        if count!=frames:raise AssertionError('scan sampling incomplete')
        if dataset not in pictured:raise RuntimeError(f'No eligible cases for {dataset}; inspect scan settings')
    write(out/'instances.csv',instances);write(out/'skipped_cases.csv',skips,list(skips[0]) if skips else ['dataset','case','reason']);assert attempted==len(instances)+len(skips)==len(entries)*frames*len(sizes)*len(budgets)
    verified=audit(out,rows,instances,repeats);summarize(out,rows)
    cfg=dict(status='fixture_only' if fixture else 'completed_real_geometry',datasets=len(entries),frames_per_dataset=frames,sizes=sizes,budgets=budgets,repeats=repeats,nominal_time_budget_s=seconds,attempted_cases=attempted,eligible_cases=len(instances),skipped_cases=len(skips),runs=len(rows),audited_solutions=verified,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=__import__('matplotlib').__version__,limitations='Raw LiDAR scan local linearized information, modeled sector dropout, no registration/ground truth/ATE; scans within a dataset are correlated; numerical certificates; nominal time limits include observed overruns; MILP and DIR-BB have different memory management; no published specialized reproduction.')
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8');return cfg

def main():
    p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');p.add_argument('--offline',action='store_true');p.add_argument('--download-only',action='store_true');p.add_argument('--frames',type=int,default=12);p.add_argument('--sizes',nargs='+',type=int,default=[24,32,48,64]);p.add_argument('--budgets',nargs='+',type=int,default=[6,8]);p.add_argument('--seconds',type=float,default=3);p.add_argument('--repeats',type=int,default=1);p.add_argument('--datasets',nargs='+',choices=list(DATASETS),default=list(DEFAULT_DATASETS));p.add_argument('--cache',type=Path,default=ROOT/'data'/'real');a=p.parse_args()
    if a.quick:a.frames=2;a.sizes=[24,48,64];a.budgets=[6];a.seconds=1.;a.repeats=1
    if not (a.frames>=1 and a.seconds>0 and a.repeats>=1 and len(set(a.datasets))==len(a.datasets) and len(set(a.sizes))==len(a.sizes) and len(set(a.budgets))==len(a.budgets) and all(4<=n<=128 and n%4==0 for n in a.sizes) and all(1<=k<=min(a.sizes) for k in a.budgets)):p.error('invalid protocol')
    entries=[]; failures=[]
    for name in a.datasets:
        print(f'Checking raw dataset: {name}',flush=True)
        try:
            entries.append(acquire(name,a.cache,a.offline));print(json.dumps(entries[-1][1]),flush=True)
        except (RuntimeError,ValueError,OSError) as exc:
            failures.append(name);print(str(exc),flush=True)
    if failures:
        print('DATA_PREFLIGHT_FAILED: '+', '.join(failures)+'. No solver runs started. Valid downloads remain cached.',flush=True)
        raise SystemExit(2)
    # Validate the planned sample and its eligibility before starting long runs.
    for path,meta in entries:
        scans=list(sample(path,meta,a.frames))
        if len(scans)!=a.frames:raise RuntimeError('Incomplete sample: '+meta['dataset'])
        eligible=sum(len(A)>=k and len(set(g))==4 for _,_,p,v,_ in scans for nb in a.sizes for A,_,_,g,_,_ in [information(p,v,nb)] for k in a.budgets)
        print(f"DATA_PREFLIGHT_OK {meta['dataset']}: {len(scans)} scans, {eligible}/{a.frames*len(a.sizes)*len(a.budgets)} eligible cases",flush=True)
        if not eligible:raise RuntimeError('No eligible optimization cases: '+meta['dataset'])
    if a.download_only:
        print('ALL_REQUESTED_DATASETS_READY; no solver runs started.',flush=True);return
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ROOT/'results'/('real_'+stamp);cfg=execute(out,entries,a.frames,a.sizes,a.budgets,a.repeats,a.seconds)
    files=list(ROOT.glob('*.py'))+list((ROOT/'tests').glob('*.py'))+[ROOT/'requirements.txt',ROOT/'README.md',ROOT/'RUN_REAL_DATA.cmd',ROOT/'docs'/'REAL_DATA_PROTOCOL.md',ROOT/'docs'/'MATHEMATICAL_METHOD.md']
    (out/'code_sha256.json').write_text(json.dumps({str(f.relative_to(ROOT)):digest(f) for f in files},indent=2),encoding='utf-8')
    z=ROOT/('validation_dirbb_real_'+stamp+'.zip')
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as arc:
        for f in sorted(out.rglob('*')):
            if f.is_file():arc.write(f,f.relative_to(out))
        for f in files:arc.write(f,'code/'+str(f.relative_to(ROOT)))
    with zipfile.ZipFile(z) as arc:assert arc.testzip() is None
    print('REAL_BENCHMARK_OK',cfg,z,flush=True)
if __name__=='__main__':main()
