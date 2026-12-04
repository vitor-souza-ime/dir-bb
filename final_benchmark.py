"""Final paper protocol. All output is English. Frozen DIR-BB core; new study driver.
Checkpointed per case, paired identical matrices, numerical certificates.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['MPLBACKEND']='Agg'
import argparse,csv,datetime,hashlib,importlib.util,io,itertools,json,math,platform,sys,time,zipfile
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
import scipy
from real_data import acquire,sample,information,digest,DEFAULT_DATASETS
from real_benchmark import solve as base_solve,check_group
from search import objective
from search_v4 import solve_anytime
from ablation import solve_ablation,VARIANTS
from independent_conic import solve_conic
from benchmark import run_trial,validate_dataset,CONDITIONS,aggregate,layout,NAMES
from paper_benchmark import cases as simulation_cases
ROOT=Path(__file__).resolve().parent
PRIMARY=('DIR-BB','Robust Greedy','Nominal Greedy','MILP-OA','MILP-OA-LP')
FROZEN={'search_v4.py':'fa2d12f62648c3454a72fab2b3802b26bcfcd69d396613a3734562980863d692','search_v3.py':'e53c3491090eaf102715466392e1d173debb507c7f0ccf8534ba3759f2de5cbe','search.py':'5a38a9b91328057c6ff80583a2e4f3e4af4c349a391515d6fcfa323d315be619'}
REF=ROOT/'private_reference'/'real_reference.zip'
SIMREF=ROOT/'private_reference'/'simulation_reference.zip'

def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def csv_write(path,rows):
    rows=list(rows)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def json_read(path):return json.loads(path.read_text(encoding='utf-8'))
def zipcsv(z,p):return list(csv.DictReader(io.StringIO(z.read(p).decode('utf-8-sig'))))
def znp(z,p):
    with np.load(io.BytesIO(z.read(p)),allow_pickle=False) as a:return {k:a[k] for k in a.files}
def assert_core():
    for p,h in FROZEN.items():
        if digest(ROOT/p)!=h:raise RuntimeError('Frozen algorithm changed: '+p)

def real_archive_scans(path,datasets):
    """Read only the user's audited archived samples. No invented raw log or timestamps."""
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('Invalid previous result archive')
        cfg=json.loads(z.read('config.json')); assert cfg['status']=='completed_real_geometry'
        for p,h in FROZEN.items():
            if hashlib.sha256(z.read('code/'+p)).hexdigest()!=h:raise ValueError('Previous solver hash differs: '+p)
        meta={m['dataset']:m for m in json.loads(z.read('datasets.json'))};rows=zipcsv(z,'instances.csv');scans={};seen=set()
        for r in rows:
            name=r['dataset']
            if name not in datasets:continue
            sf=r['scan'];key=(name,int(r['line']))
            if key not in scans:scans[key]=znp(z,sf)
            d=scans[key];A,I,J,g,blocks,bins=information(d['points'],d['valid'],int(r['nominal_blocks']))
            raw=z.read(r['matrix']);assert hashlib.sha256(raw).hexdigest()==r['matrix_sha256'];q=znp(z,r['matrix'])
            for key2,x in [('A',A),('I',I),('J',J),('g',g),('blocks',blocks),('angular_bins',bins)]:np.testing.assert_allclose(x,q[key2],rtol=1e-11,atol=1e-10)
            assert r['raw_sha256']==meta[name]['sha256'] and int(q['k'])==int(r['k']);seen.add((name,int(r['line']),int(r['nominal_blocks']),int(r['k'])))
        out={}
        for name in datasets:
            if name not in meta:continue
            s=[(int(d['record_index']),line,d['points'],d['valid'],d['angles']) for (ds,line),d in scans.items() if ds==name]
            s.sort(key=lambda r:r[0]);assert len(s)==int(cfg['frames_per_dataset'])
            assert sum(x[0]==name for x in seen)==len(s)*len(cfg['sizes'])*len(cfg['budgets'])
            out[name]=(dict(meta[name],sample_source='previous user result archive; raw log not bundled',reference_sha256=digest(path)),s)
        return out

def collect_real(a):
    archived=real_archive_scans(a.reference,[n for n in a.datasets if n!='aces3_austin']) if a.reference.is_file() and not a.raw_all else {}
    all_scans={};failures=[]
    for n in a.datasets:
        try:
            if n in archived:
                m,s=archived[n];s=s if not a.quick else s[:1]
            else:
                path,m=acquire(n,a.cache,a.offline)
                if not a.quick and m[m['selected_stream']]<1000:raise ValueError('Paper profile requires at least 1,000 usable source scans; excerpts are not accepted')
                s=list(sample(path,m,1 if a.quick else 12));m=dict(m,sample_source='raw CARMEN log')
            all_scans[n]=(m,s)
            print(f'DATA_READY {n}: {len(s)} selected real scans; {m["sample_source"]}',flush=True)
        except Exception as exc:
            failures.append(n);print(f'DATA_FAILED {n}: {exc}',flush=True)
    if failures:raise RuntimeError('Required dataset preflight failed: '+', '.join(failures)+'. No final solver runs started.')
    return all_scans

def prepare(out,a,real):
    sizes=[24,48] if a.quick else [24,32,48,64];ks=[6] if a.quick else [6,8]
    mats=out/'matrices';mats.mkdir(exist_ok=True);scandir=out/'scans';scandir.mkdir(exist_ok=True)
    rows=[];skips=[]
    def add(meta,A,I,J,g,**extra):
        assert len(A)==meta['n'] and meta['k']<=len(A) and np.linalg.eigvalsh(I).min()>0
        assert np.linalg.eigvalsh(A).min()>=-1e-8
        fn=f'matrices/{len(rows):05d}.npz';p=out/fn;np.savez_compressed(p,A=A,I=I,J=J,g=g,k=meta['k'],**extra)
        rows.append(dict(meta,matrix=fn,matrix_sha256=digest(p)))
    for name,(m,scans) in real.items():
        n0=len(rows)
        for idx,line,p,v,ang in scans:
            sf=f'scans/{name}_{line}.npz';np.savez_compressed(out/sf,points=p,valid=v,angles=ang,line=line,record_index=idx)
            for nb in sizes:
                A,I,J,g,blocks,bins=information(p,v,nb)
                for k in ks:
                    b=dict(source='real',dataset=name,frame=line,record_index=idx,nominal_blocks=nb,n=len(A),k=k,case=f'{name}:{line}:{nb}:{k}',scan=sf,raw_sha256=m['sha256'])
                    if len(A)<k or len(set(g))!=4:skips.append(dict(b,reason='insufficient eligible blocks or failure groups'));continue
                    add(b,A,I,J,g,blocks=blocks,angular_bins=bins)
        if len(rows)==n0:raise RuntimeError('No eligible cases in '+name)
    ar=SimpleNamespace(frames=1 if a.quick else 6,sizes=sizes,budgets=ks,synthetic=1 if a.quick else 12,carmen=[])
    for m,A,I,J,g in simulation_cases(ar):
        base=dict(source=m['source'],dataset=m['scene'],frame=m['frame'],nominal_blocks=m['nominal_blocks'],n=m['n'],k=m['k'],case=m['case'],raw_sha256=m['sha256'])
        add(base,A,I,J,g)
    assert len({r['case'] for r in rows})==len(rows)
    expected=sum(len(s)*len(sizes)*len(ks) for _,s in real.values())+(3*ar.frames+ar.synthetic)*len(sizes)*len(ks)
    assert len(rows)+len(skips)==expected
    atomic_json(out/'dataset_provenance.json',[m for m,_ in real.values()]);atomic_json(out/'skipped_cases.json',skips)
    csv_write(out/'skipped_cases.csv',skips);csv_write(out/'instances.csv',rows);atomic_json(out/'instances.json',rows)
    return rows

def read_matrix(out,m):
    p=out/m['matrix'];assert digest(p)==m['matrix_sha256']
    with np.load(p,allow_pickle=False) as a:return tuple(a[x] for x in ('A','I','J','g'))

def nominal(A,I,J,g,k):
    def cost(sets):return np.einsum('ti,bij,tj->bt',J,np.linalg.inv(I+A[sets].sum(1)),J).max(1)
    s=np.arange(len(A))
    while len(s)>k:
        ss=np.array([np.delete(s,i) for i in range(len(s))]);s=ss[cost(ss).argmin()]
    while k<len(A):
        ss=np.array([np.sort(np.r_[np.delete(s,i),j]) for i in range(k) for j in range(len(A)) if j not in s]);v=cost(ss);ix=v.argmin()
        if v[ix]>=cost(s[None])[0]-1e-13:break
        s=ss[ix]
    return float(objective(s[None],A,I,J,g)[0]),s,dict(lower_bound=0.,status='heuristic')

def pack_result(method,A,I,J,g,k,seconds,fn):
    t=time.perf_counter();v,s,st=fn();dt=time.perf_counter()-t;v=float(v);L=float(st['lower_bound']);s=np.asarray(s,int)
    assert len(s)==k and len(set(s))==k and min(s)>=0 and max(s)<len(A)
    np.testing.assert_allclose(v,objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12)
    if not 0<=L<=v+1e-12 or not np.isfinite(v):raise ArithmeticError('Invalid bound')
    heur=st['status']=='heuristic';gap=max(0.,v-L)/v;cert=not heur and st['status']=='certified_tolerance' and gap<=1e-7+1e-12
    r=dict(method=method,objective=v,lower_bound=L,gap='' if heur else gap,certified=int(cert),status=st['status'],elapsed_s=dt,budget_s='' if heur else seconds,overrun_s='' if heur else max(0.,dt-seconds),subset=json.dumps(s.tolist()))
    for key in ('nodes','leaves','peak_frontier','heuristic_evals','lp_iterations','iterations','pruned_inherited','pruned_affine','pruned_union','pruned_directional_family'):
        r[key]=st.get(key,'')
    return r

def run_one(method,A,I,J,g,k,seconds,cap=200000):
    if method=='Nominal Greedy':return pack_result(method,A,I,J,g,k,seconds,lambda:nominal(A,I,J,g,k))
    if method=='MISOCP-SCIP':return pack_result(method,A,I,J,g,k,seconds,lambda:solve_conic(A,I,J,g,k,seconds))
    if method in VARIANTS:return pack_result(method,A,I,J,g,k,seconds,lambda:solve_ablation(A,I,J,g,k,seconds,variant=method,max_frontier=cap))
    if method=='DIR-BB':return pack_result(method,A,I,J,g,k,seconds,lambda:solve_anytime(A,I,J,g,k,seconds,max_frontier=cap))
    return base_solve(method,A,I,J,g,k,seconds)

def exhaustive(A,I,J,g,k):
    it=itertools.combinations(range(len(A)),k);best=float('inf');s=None;n=0
    while True:
        x=np.asarray(list(itertools.islice(it,1024)),int)
        if not len(x):break
        vals=objective(x,A,I,J,g);i=vals.argmin();n+=len(x)
        if vals[i]<best:best=float(vals[i]);s=x[i].copy()
    return best,s,dict(lower_bound=best,status='certified_tolerance',nodes=n,leaves=n)

def choose(rows,limit,sizes=(48,64),ks=(6,8)):
    groups=defaultdict(list)
    for r in rows:
        if r['nominal_blocks'] in sizes and r['k'] in ks:groups[r['source'],r['dataset'],r['nominal_blocks'],r['k']].append(r)
    result=[]
    for key,rr in sorted(groups.items()):
        rr.sort(key=lambda x:x['frame']);ids=np.linspace(0,len(rr)-1,min(limit,len(rr)),dtype=int);result.extend(rr[i] for i in ids)
    return result

def checkpoint(out,stage,idx,m,methods,seconds,cap=200000):
    p=out/'checkpoints'/stage/f'{idx:05d}.json';p.parent.mkdir(parents=True,exist_ok=True)
    A,I,J,g=read_matrix(out,m);k=m['k'];key=dict(stage=stage,case=m['case'],methods=list(methods),seconds=seconds,cap=cap,matrix_sha256=m['matrix_sha256'])
    if p.exists():
        stored=json_read(p);assert stored['key']==key;rr=stored['rows'];audit_group(rr,A,I,J,g,k);return rr
    order=np.random.default_rng(74031+idx).permutation(methods);rr=[]
    for meth in order:
        r=run_one(str(meth),A,I,J,g,k,seconds,cap);rr.append(dict(m,study=stage,frontier_cap=cap,**r))
    audit_group(rr,A,I,J,g,k);atomic_json(p,dict(key=key,rows=rr));print(stage,idx,m['case'],[(r['method'],r['status']) for r in rr],flush=True);return rr

def audit_group(rr,A,I,J,g,k):
    assert len({r['method'] for r in rr})==len(rr)
    for r in rr:
        s=np.array(json.loads(r['subset']),int);assert len(s)==k and len(set(s))==k and min(s)>=0 and max(s)<len(A)
        np.testing.assert_allclose(r['objective'],objective(s[None],A,I,J,g)[0],rtol=1e-9,atol=1e-12)
        assert 0<=r['lower_bound']<=r['objective']+1e-12
    check_group(rr)

def loss_rows(out,primary):
    result=[]
    for r in primary:
        A,I,J,g=read_matrix(out,r);s=np.array(json.loads(r['subset']),int)
        for f in [-1,*range(int(max(g))+1)]:
            sel=s if f==-1 else s[g[s]!=f];P=np.linalg.inv(I+A[sel].sum(0));val=float(np.einsum('ti,ij,tj->t',J,P,J).max())
            result.append(dict(case=r['case'],source=r['source'],dataset=r['dataset'],nominal_blocks=r['nominal_blocks'],k=r['k'],method=r['method'],failure_group=f,retained_blocks=len(sel),directional_variance=val))
    return result

def exact_checks(out,rows,quick):
    outrows=[]
    # Same matrices, deterministic first 12 blocks; not a full-size certification claim.
    for m in choose(rows,1,sizes=(24,),ks=(6,)):
        A,I,J,g=read_matrix(out,m);A=A[:12];g=g[:12];k=min(4,len(A));
        v,s,st=exhaustive(A,I,J,g,k)
        for meth in ('DIR-BB',*VARIANTS):
            r=run_one(meth,A,I,J,g,k,1. if quick else 3.)
            assert r['lower_bound']<=v+max(1e-12,1e-7*v) and r['objective']>=v-max(1e-12,1e-7*v)
            if r['certified']:np.testing.assert_allclose(r['objective'],v,rtol=2e-7,atol=1e-12)
            outrows.append(dict(source=m['source'],dataset=m['dataset'],parent_case=m['case'],n=len(A),k=k,exhaustive_objective=v,exhaustive_combinations=math.comb(len(A),k),**r))
    csv_write(out/'exact_small_checks.csv',outrows);return outrows

def localization(out,a):
    names={'dir_bb_v4':'DIR-BB','robust_greedy':'Robust Greedy','nominal':'Nominal exact selection','full_scan':'Full-scan ICP','odometry':'Odometry'};ep=[];steps=[]
    scenes=NAMES[:1] if a.quick else NAMES;conditions=['sector_loss'] if a.quick else CONDITIONS;seeds=[99000] if a.quick else range(99000,99003)
    for scene in scenes:
        d=json.loads((ROOT/'data'/f'webots_{scene}.json').read_text());validate_dataset(d,'webots',scene)
        if a.quick:d['frames']=d['frames'][:12]
        for seed in seeds:
            for cond in conditions:
                p=out/'checkpoints'/'localization'/f'{scene}_{seed}_{cond}.json';p.parent.mkdir(parents=True,exist_ok=True)
                if p.exists():x=json_read(p);e,s=x['episodes'],x['steps']
                else:
                    e,s=run_trial(d,seed,cond,list(names));
                    for r in e+s:
                        r['method']=names[r['method']]
                        for k,v in list(r.items()):
                            if isinstance(v,(float,np.floating)) and not np.isfinite(v):r[k]=None
                            elif isinstance(v,np.integer):r[k]=int(v)
                    atomic_json(p,dict(episodes=e,steps=s))
                ep.extend(e);steps.extend(s);print('LOCALIZATION',scene,seed,cond,flush=True)
    csv_write(out/'localization_episodes.csv',ep);csv_write(out/'localization_steps.csv',steps);csv_write(out/'localization_summary.csv',aggregate(ep,['condition','method']));return ep,steps

def config_signature(a):
    return dict(profile='quick' if a.quick else 'paper',datasets=list(a.datasets),seconds=a.seconds,raw_all=a.raw_all,conic=a.conic,localization=not a.skip_localization,reference_sha256=digest(a.reference) if a.reference.is_file() and not a.raw_all else None,code={str(p.relative_to(ROOT)):digest(p) for p in sorted(ROOT.glob('*.py'))},python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__)

def main():
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',choices=DEFAULT_DATASETS,default=list(DEFAULT_DATASETS));p.add_argument('--cache',type=Path,default=ROOT/'data'/'real');p.add_argument('--reference',type=Path,default=REF);p.add_argument('--raw-all',action='store_true');p.add_argument('--offline',action='store_true');p.add_argument('--download-only',action='store_true');p.add_argument('--quick',action='store_true');p.add_argument('--seconds',type=float,default=3.);p.add_argument('--out',type=Path);p.add_argument('--conic',action='store_true');p.add_argument('--skip-localization',action='store_true');a=p.parse_args();assert_core()
    if a.seconds<=0 or len(a.datasets)!=len(set(a.datasets)):p.error('Invalid protocol')
    if a.quick:a.seconds=min(a.seconds,.3)
    if a.conic and importlib.util.find_spec('pyscipopt') is None:p.error('SCIP not installed. Run INSTALL_CONIC.cmd first or omit --conic.')
    out=a.out or ROOT/'results'/('final_quick' if a.quick else 'final_paper');sig=config_signature(a)
    if a.download_only:
        real=collect_real(a)
        for n,(_,ss) in real.items():
            eligible=sum(len(A)>=k and len(set(g))==4 for _,_,p,v,_ in ss for nb in ([24,48] if a.quick else [24,32,48,64]) for A,_,_,g,_,_ in [information(p,v,nb)] for k in ([6] if a.quick else [6,8]))
            if not eligible:raise RuntimeError('No eligible cases: '+n)
            print('ELIGIBLE',n,eligible,flush=True)
        print('ALL_REQUESTED_DATASETS_READY; no solver runs started.',flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():
        if json_read(out/'protocol.json')!=sig:raise RuntimeError('Protocol changed. Use a different --out directory; do not mix timings.')
    else:atomic_json(out/'protocol.json',sig)
    rows=json_read(out/'instances.json') if (out/'instances.json').exists() else prepare(out,a,collect_real(a))
    primary=[];ab=[];sensitivity=[];conic=[]
    for i,m in enumerate(rows):primary.extend(checkpoint(out,'primary',i,m,PRIMARY,a.seconds))
    csv_write(out/'primary_runs.csv',primary)
    abcases=choose(rows,1 if a.quick else 3,sizes=(48,) if a.quick else (48,64));
    for i,m in enumerate(abcases):ab.extend(checkpoint(out,'ablation',i,m,VARIANTS,a.seconds))
    csv_write(out/'ablation_runs.csv',ab)
    scases=choose(rows,1,sizes=(48,) if a.quick else (48,64),ks=(6,) if a.quick else (8,))
    for i,m in enumerate(scases):
        for cap in (50000,200000,500000):sensitivity.extend(checkpoint(out,f'frontier_{cap}',i,m,('DIR-BB',),a.seconds,cap))
        for sec in ((.1,.3) if a.quick else (1.,3.,10.)):sensitivity.extend(checkpoint(out,f'time_{sec:g}',i,m,('DIR-BB','MILP-OA','MILP-OA-LP'),sec))
    csv_write(out/'sensitivity_runs.csv',sensitivity)
    if a.conic:
        for i,m in enumerate(choose(rows,1,sizes=(24,48) if a.quick else (24,48,64),ks=(6,))):conic.extend(checkpoint(out,'conic',i,m,('DIR-BB','MILP-OA-LP','MISOCP-SCIP'),a.seconds))
        csv_write(out/'conic_runs.csv',conic)
    # Check bounds and all feasible objectives jointly across every study of each full-size case.
    cross=defaultdict(list)
    for r in primary+ab+sensitivity+conic:cross[r['case']].append(r)
    cross_rows=[]
    for case,rs in sorted(cross.items()):
        best=min(r['objective'] for r in rs);lower=max(r['lower_bound'] for r in rs)
        if lower>best+max(1e-12,1e-7*best):raise ArithmeticError('Cross-study lower bound contradicts feasible value: '+case)
        if any(r['certified'] and r['objective']>best+max(1e-12,2e-7*best) for r in rs):raise ArithmeticError('Cross-study certified objective contradicts feasible value: '+case)
        cross_rows.append(dict(case=case,runs=len(rs),best_feasible=best,largest_lower_bound=lower,combined_gap=max(0.,best-lower)/best))
    csv_write(out/'cross_study_audit.csv',cross_rows)
    exact=exact_checks(out,rows,a.quick);loss=loss_rows(out,primary);csv_write(out/'failure_scenarios.csv',loss)
    ep,steps=localization(out,a) if not a.skip_localization else ([],[])
    from final_report import report
    report(out,primary,ab,sensitivity,conic,loss,ep,steps)
    status='quick_diagnostic_not_paper' if a.quick else ('completed_three_dataset_protocol' if set(a.datasets)==set(DEFAULT_DATASETS) else 'completed_selected_dataset_protocol')
    summary=dict(status=status,real_datasets=list(a.datasets),eligible_cases=len(rows),skipped_cases=len(json_read(out/'skipped_cases.json')),primary_runs=len(primary),ablation_runs=len(ab),sensitivity_runs=len(sensitivity),conic_runs=len(conic),exact_checks=len(exact),failure_scenario_rows=len(loss),localization_episodes=len(ep),localization_steps=len(steps),numeric_certificates=True,cross_study_cases=len(cross_rows),conic_status='executed' if a.conic else 'not_requested',limitations=['Real data: local linearized scan geometry, not physical trajectory ground truth.','Webots: known-map replay; modeled dropout after selection.','Correlated scans; synthetic independent seeds only for inferential intervals.','Time limits are nominal and memory policies differ.','Optional SCIP model is independently formulated, not a paper-specific reproduction.'])
    atomic_json(out/'completion.json',summary)
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');z=ROOT/f'validation_dirbb_final_{stamp}.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as arc:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.tmp':arc.write(f,f.relative_to(out))
        for f in sorted(ROOT.glob('*.py')):arc.write(f,'code/'+f.name)
        for f in sorted((ROOT/'tests').glob('*.py')):arc.write(f,'code/tests/'+f.name)
        for f in sorted((ROOT/'docs').glob('*.md')):arc.write(f,'code/docs/'+f.name)
        for f in (ROOT/'requirements.txt',ROOT/'README.md',ROOT/'RUN_FINAL.cmd'):arc.write(f,'code/'+f.name)
    with zipfile.ZipFile(z) as arc:assert arc.testzip() is None
    print('FINAL_BENCHMARK_OK',json.dumps(summary),str(z),flush=True)
if __name__=='__main__':main()
