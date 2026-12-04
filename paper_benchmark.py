"""Paired benchmark: exact same matrices, randomized method order, equal time budget.
No completed-case-only speed ratios for timeouts. Reproducible matrices archived.
"""
import argparse,csv,hashlib,json,math,platform,sys,time
from pathlib import Path
import numpy as np
from scipy import __version__ as scipy_version
from benchmark import groups,directions,PRIOR,validate_dataset,write
from scenes import ROOT,NAMES,layout
from search import objective,instance,exact_batch
from search_v4 import solve_anytime
from outer_approx import solve_oa
from carmen_input import real_cases

METHODS=['greedy','v3_bounds','v4','milp_oa']

def cases(args):
    for scene in NAMES:
        path=ROOT/'data'/f'webots_{scene}.json';raw=path.read_bytes();d=json.loads(raw);validate_dataset(d,'webots',scene);seg=np.array(layout(scene)).reshape(-1,2,2)
        # Prespecified frames excluding v3 replay frames (7,22,37,52) and OA (10,49).
        available=[i for i in range(2,len(d['frames'])-2) if i not in (7,10,22,37,49,52)]
        for i in [available[x] for x in np.linspace(0,len(available)-1,args.frames,dtype=int)]:
            f=d['frames'][i];rng=np.random.default_rng(991231+i);p=np.array(f['command'])+rng.normal(0,[.065,.065,.025]);cloud=np.array(f['points'])+rng.normal(0,.025,np.array(f['points']).shape)
            for nb in args.sizes:
                _,A,g=groups(cloud,p,seg,nb,3);J=directions(p[2]);n=len(A)
                for k in args.budgets:
                    if n<k:raise ValueError(f'Insufficient blocks {scene} {i} {nb}: {n}')
                    yield dict(source='webots_replay',scene=scene,frame=i,nominal_blocks=nb,n=n,k=k,sha256=hashlib.sha256(raw).hexdigest(),case=f'webots:{scene}:{i}:{nb}:{k}'),A,PRIOR,J,g
    for seed in range(88100,88100+args.synthetic):
        for nb in args.sizes:
            A,I,J,g=instance(seed,nb)
            for k in args.budgets:
                yield dict(source='synthetic_independent',scene='random_geometry',frame=seed,nominal_blocks=nb,n=nb,k=k,sha256='',case=f'synthetic:{seed}:{nb}:{k}'),A,I,J,g
    yield from real_cases(args.carmen,args.frames,args.sizes,args.budgets)


def run_method(m,A,I,J,g,k,seconds):
    start=time.perf_counter()
    if m=='greedy':
        v,s,st=exact_batch(A,I,J,g,k,'greedy');st.update(lower_bound=0.,relative_gap=1.,status='heuristic')
    elif m=='milp_oa':v,s,st=solve_oa(A,I,J,g,k,seconds=seconds)
    else:v,s,st=solve_anytime(A,I,J,g,k,seconds=seconds,mode=m)
    elapsed=time.perf_counter()-start;v=float(v);lb=float(st['lower_bound']);gap=max(0.,v-lb)/max(v,1e-15)
    if len(s)!=k or len(set(s))!=k or min(s)<0 or max(s)>=len(A):raise AssertionError('invalid subset')
    np.testing.assert_allclose(v,objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12)
    if not (np.isfinite(v) and np.isfinite(lb) and 0<=lb<=v+1e-12):raise AssertionError('invalid bounds')
    status=st['status']
    if status=='certified_tolerance' and gap>1e-7+1e-12:status='tolerance_not_met'
    return dict(method=m,objective=v,lower_bound=lb,relative_gap=gap,status=status,certified=int(status=='certified_tolerance'),ms=elapsed*1000,nodes=st.get('nodes',-1),leaves=st.get('leaves',-1),heuristic_evals=st.get('heuristic_evals',-1),lp_iterations=st.get('lp_iterations',-1),oa_iterations=st.get('iterations',-1),peak_frontier=st.get('peak_frontier',-1),subset=json.dumps(s.tolist()))


def verify_case(rr):
    best=min(r['objective'] for r in rr);low=max(r['lower_bound'] for r in rr)
    if low>best+max(1e-12,1e-7*best):raise AssertionError(f'inconsistent cross-method bounds {rr[0]["case"]}: {low} > {best}')
    for r in rr:
        if r['certified'] and r['objective']>best+max(1e-12,2e-7*best):raise AssertionError('certified objective mismatch')
        r.update(best_observed=best,best_observed_excess=max(0.,(r['objective']-best)/best),shared_lower_bound=low)


def summary(out,rows):
    res=[];paired=[]
    keys=sorted({(r['source'],r['nominal_blocks'],r['k']) for r in rows})
    for key in keys:
        d=[r for r in rows if (r['source'],r['nominal_blocks'],r['k'])==key];ix={(r['case'],r['rep'],r['method']):r for r in d}
        for m in METHODS:
            a=[r for r in d if r['method']==m]
            res.append(dict(source=key[0],nominal_blocks=key[1],k=key[2],method=m,runs=len(a),distinct_cases=len({r['case'] for r in a}),certified=sum(r['certified'] for r in a),mean_gap=float(np.mean([r['relative_gap'] for r in a])),median_gap=float(np.median([r['relative_gap'] for r in a])),mean_ms=float(np.mean([r['ms'] for r in a])),median_ms=float(np.median([r['ms'] for r in a])),mean_excess=float(np.mean([r['best_observed_excess'] for r in a])),frontier_limits=sum(r['status']=='frontier_limit' for r in a),time_limits=sum(r['status']=='time_limit' for r in a)))
        for m in ('v3_bounds','milp_oa'):
            p=[(r,ix[r['case'],r['rep'],m]) for r in d if r['method']=='v4']; both=[(a,b) for a,b in p if a['certified'] and b['certified']]
            # repetitions are technical measurements; median per problem before summaries
            dc={}
            for a,b in p:dc.setdefault(a['case'],[]).append(b['relative_gap']-a['relative_gap'])
            deltas=np.array([np.median(v) for v in dc.values()]); speeds=[b['ms']/a['ms'] for a,b in both]
            paired.append(dict(source=key[0],nominal_blocks=key[1],k=key[2],comparator=m,cases=len(dc),mean_case_gap_improvement=float(deltas.mean()),median_case_gap_improvement=float(np.median(deltas)),cases_gap_improved=int((deltas>1e-9).sum()),cases_gap_worse=int((deltas< -1e-9).sum()),both_certified_runs=len(both),median_speedup_both_certified=float(np.median(speeds)) if speeds else '',v4_certified=sum(a['certified'] for a,b in p),comparator_certified=sum(b['certified'] for a,b in p)))
    write(out/'summary.csv',res);write(out/'paired_summary.csv',paired)
    ci=[];rng=np.random.default_rng(65419)
    for key in keys:
        if key[0]!='synthetic_independent':continue
        d=[r for r in rows if (r['source'],r['nominal_blocks'],r['k'])==key];ix={(r['case'],r['rep'],r['method']):r for r in d}
        for m in ('v3_bounds','milp_oa'):
            dc={}
            for a in d:
                if a['method']!='v4':continue
                b=ix[a['case'],a['rep'],m];dc.setdefault(a['case'],[]).append(b['relative_gap']-a['relative_gap'])
            z=np.array([np.median(v) for v in dc.values()]);lo=hi=''
            if len(z)>=2:lo,hi=np.quantile(z[rng.integers(len(z),size=(5000,len(z)))].mean(1),[.025,.975])
            ci.append(dict(nominal_blocks=key[1],k=key[2],comparator=m,independent_seeds=len(z),mean_gap_improvement=float(z.mean()),ci95_low=lo,ci95_high=hi))
    if ci:write(out/'synthetic_paired_bootstrap.csv',ci)
    # Within-scene descriptive analysis; no independence assumption for adjacent scans.
    scene=[]
    for key in sorted({(r['source'],r['scene'],r['nominal_blocks'],r['k'],r['method']) for r in rows}):
        a=[r for r in rows if (r['source'],r['scene'],r['nominal_blocks'],r['k'],r['method'])==key];scene.append(dict(zip(['source','scene','nominal_blocks','k','method'],key),runs=len(a),certified=sum(r['certified'] for r in a),mean_gap=float(np.mean([r['relative_gap'] for r in a])),mean_ms=float(np.mean([r['ms'] for r in a]))))
    write(out/'by_scene.csv',scene)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for source in sorted({r['source'] for r in res}):
        for k in sorted({r['k'] for r in res if r['source']==source}):
            a=[r for r in res if r['source']==source and r['k']==k];sizes=sorted({r['nominal_blocks'] for r in a})
            for metric,label in [('mean_gap','Mean relative certificate gap'),('certified','Certified fraction')]:
                fig,ax=plt.subplots(figsize=(6,4))
                for m in METHODS[1:]:
                    z=[next(r for r in a if r['nominal_blocks']==n and r['method']==m) for n in sizes];ax.plot(sizes,[r[metric]/r['runs'] if metric=='certified' else r[metric] for r in z],marker='o',label=m)
                ax.set(xlabel='Nominal blocks',ylabel=label);ax.legend();fig.tight_layout();fig.savefig(out/f'{source}_k{k}_{metric}.png',dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--frames',type=int,default=6);p.add_argument('--sizes',nargs='+',type=int,default=[24,32,48,64]);p.add_argument('--budgets',nargs='+',type=int,default=[6,8]);p.add_argument('--seconds',type=float,default=3);p.add_argument('--repeats',type=int,default=2);p.add_argument('--synthetic',type=int,default=12);p.add_argument('--carmen',nargs='*',default=[]);a=p.parse_args();assert 1<=a.frames<=50 and a.seconds>0 and a.repeats>=1 and a.synthetic>=0;assert len(set(a.sizes))==len(a.sizes) and len(set(a.budgets))==len(a.budgets);assert all(n>=max(a.budgets) and n%4==0 for n in a.sizes)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'matrices').mkdir();rows=[];manifest=[]
    for ix,(meta,A,I,J,g) in enumerate(cases(a)):
        np.savez_compressed(out/'matrices'/f'{ix:05d}.npz',A=A,I=I,J=J,g=g,k=meta['k']);manifest.append(dict(meta,matrix=f'matrices/{ix:05d}.npz'))
        for rep in range(a.repeats):
            order=np.random.default_rng(98731+ix*101+rep).permutation(METHODS);rr=[]
            for m in order:
                r=run_method(m,A,I,J,g,meta['k'],a.seconds);rr.append(dict(meta,rep=rep,time_budget_s=a.seconds,**r))
            verify_case(rr);rows.extend(rr);write(out/'runs.csv',rows)
        print(meta['case'],[(r['method'],round(r['relative_gap']*100,3),round(r['ms'],1),r['status']) for r in rr],flush=True)
    assert len(rows)==len(manifest)*a.repeats*len(METHODS) and len(manifest)>0
    write(out/'instances.csv',manifest);summary(out,rows);(out/'config.json').write_text(json.dumps(dict(protocol=vars(a),instances=len(manifest),runs=len(rows),python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy_version,limitations='Webots replay, three base trajectories; synthetic geometry independent by seed; optional FLASER geometry only; numerical certificates; no claim of original published baseline reproduction'),indent=2));print('PAPER_BENCHMARK_OK',len(manifest),len(rows))
if __name__=='__main__':main()
