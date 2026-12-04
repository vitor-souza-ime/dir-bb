"""Known-map point-to-line ICP; truth used only for evaluation and capture check."""
import argparse,csv,itertools,json,platform,time,sys,hashlib
from pathlib import Path
import numpy as np
from scenes import ROOT,NAMES,layout
from search import exact_batch,objective
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
METHODS=['odometry','nominal','robust_greedy','union_bb','dir_bb','full','full_scan']
CONDITIONS=['clean','sector_loss','burst_loss','outliers']
SIGMA=.045; PRIOR=np.diag(1/np.array([.22,.22,.09])**2); K=6; MAX_POINTS=10

def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi

def rot(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def compose(p,d):return np.r_[p[:2]+rot(p[2])@d[:2],wrap(p[2]+d[2])]

def relative(p,q):return np.r_[rot(p[2]).T@(q[:2]-p[:2]),wrap(q[2]-p[2])]

def associate(points,pose,segments):
    world=points@rot(pose[2]).T+pose[:2]; starts=segments[:,0]; vec=segments[:,1]-starts
    u=np.clip(np.einsum('nsi,si->ns',world[:,None,:]-starts,vec)/(vec**2).sum(1),0,1)
    near=starts+u[...,None]*vec;dist=np.linalg.norm(world[:,None,:]-near,axis=-1);idx=dist.argmin(1); q=near[np.arange(len(points)),idx]; n=vec[idx][:,::-1]*[-1.,1.];n/=np.linalg.norm(n,axis=1)[:,None]
    delta=world-pose[:2];h=np.c_[n,-n[:,0]*delta[:,1]+n[:,1]*delta[:,0]];r=np.sum((world-q)*n,axis=1)
    return h,r,dist[np.arange(len(points)),idx]

def groups(points,pose,segments,bins_count=12,points_per_block=MAX_POINTS):
    h,r,d=associate(points,pose,segments); angle=(np.arctan2(points[:,1],points[:,0])+np.pi)%(2*np.pi); bins=np.minimum((angle/(2*np.pi)*bins_count).astype(int),bins_count-1)
    blocks=[]; matrices=[];g=[]
    for b in range(bins_count):
        ids=np.flatnonzero((bins==b)&(d<.65));ids=ids[np.argsort(angle[ids])]
        if len(ids)<points_per_block:continue
        ids=ids[np.linspace(0,len(ids)-1,points_per_block).astype(int)]
        w=np.minimum(1,.12/np.maximum(np.abs(r[ids]),1e-10))/SIGMA**2
        blocks.append(ids); matrices.append(h[ids].T@(w[:,None]*h[ids]));g.append(b//(bins_count//4))
    return blocks,np.array(matrices).reshape(-1,3,3),np.array(g,dtype=int)

def directions(yaw):
    n=[-np.sin(yaw),np.cos(yaw)];return np.array([[*n,.8],[*n,1.6]])

def pick(method,A,g,J,k):
    n=len(A)
    if n==0:return np.array([],int),float('nan'),0
    if method=='full':s=np.arange(n);return s,float(objective(s[None],A,PRIOR,J,g)[0]),0
    if method=='nominal':
        sets=np.array(list(itertools.combinations(range(n),k))); cov=np.linalg.inv(PRIOR+A[sets].sum(1));val=np.einsum('ti,bij,tj->bt',J,cov,J).max(1);s=sets[val.argmin()];return s,float(objective(s[None],A,PRIOR,J,g)[0]),len(sets)
    if method=='dir_bb_v4':
        from search_v4 import solve_anytime
        v,s,st=solve_anytime(A,PRIOR,J,g,k,seconds=3.,mode='v4');return s,float(v),st['nodes']
    if method=='dir_bb_v3':
        from search_v3 import solve
        v,s,st=solve(A,PRIOR,J,g,k,'joint');return s,float(v),st['nodes']
    m={'robust_greedy':'greedy','union_bb':'union','dir_bb':'directional'}[method]
    v,s,st=exact_batch(A,PRIOR,J,g,k,m);return s,float(v),st['nodes']

def register(points,prior,segments):
    pose=prior.copy()
    for _ in range(8):
        if len(points)==0:break
        h,r,d=associate(points,pose,segments);ok=d<.65;h=h[ok];r=r[ok]
        if len(r)<3:break
        w=np.minimum(1,.12/np.maximum(np.abs(r),1e-10))/SIGMA**2;err=pose-prior;err[2]=wrap(err[2]);dx=np.linalg.solve(PRIOR+h.T@(w[:,None]*h),-h.T@(w*r)-PRIOR@err);pose+=dx;pose[2]=wrap(pose[2])
        if np.linalg.norm(dx)<1e-5:break
    return pose

def validate_dataset(data,source,scene):
    if data['source']!=source or data['scene']!=scene:raise ValueError('source/scene mismatch')
    frames=data['frames'];distances=[]
    if len(frames)<10:raise ValueError('not enough frames')
    for f in frames:
        points=np.array(f['points'],float);truth=np.array(f['truth'],float);cmd=np.array(f['command'],float)
        if points.ndim!=2 or points.shape[1]!=2 or len(points)<40 or not np.isfinite(points).all() or not np.isfinite(truth).all() or not np.isfinite(cmd).all():raise ValueError('invalid frame')
        _,_,d=associate(points,truth,np.array(layout(scene)).reshape(-1,2,2));distances.extend(d)
        if np.linalg.norm(truth[:2]-cmd[:2])>.05 or abs(wrap(truth[2]-cmd[2]))>.05:raise ValueError('carrier did not follow commands')
    if np.median(distances)>.08 or np.quantile(distances,.9)>.18:raise ValueError('map/point-cloud calibration failed; inspect lidar axes and world geometry')
    return dict(frames=len(frames),median_map_distance=float(np.median(distances)),p90_map_distance=float(np.quantile(distances,.9)))

def run_trial(data,seed,condition,methods):
    rng=np.random.default_rng(seed);frames=data['frames'];segments=np.array(layout(data['scene'])).reshape(-1,2,2);truth=np.array([f['truth'] for f in frames]);cmd=np.array([f['command'] for f in frames]);poses={m:cmd[0].copy() for m in methods}; history={m:[poses[m].copy()] for m in methods};steps=[];fail=-1
    for i in range(1,len(frames)):
        delta=relative(cmd[i-1],cmd[i]);delta+=rng.normal(0,[.065,.065,.025]);cloud=np.array(frames[i]['points'],float);cloud+=rng.normal(0,.025,cloud.shape)
        if condition=='sector_loss':fail=int(rng.integers(4)) if rng.random()<.65 else -1
        elif condition=='burst_loss':
            if (i-1)%8==0:fail=int(rng.integers(4))
        else:fail=-1
        if condition=='outliers':
            bad=rng.choice(len(cloud),max(1,len(cloud)//5),replace=False);cloud[bad]+=rng.normal(0,.5,(len(bad),2))
        for method in methods:
            t=time.perf_counter();prior=compose(poses[method],delta);sel_time=0;val=float('nan');nodes=0;kept=0;n=0;gap=float('nan');check_ms=float('nan');union_nodes=-1
            if method=='odometry':pose=prior
            elif method=='full_scan':
                sector=np.minimum((((np.arctan2(cloud[:,1],cloud[:,0])+np.pi)%(2*np.pi))/(2*np.pi)*4).astype(int),3); ids=np.flatnonzero(sector!=fail);kept=len(ids);pose=register(cloud[ids],prior,segments)
            else:
                blocks,A,g=groups(cloud,prior,segments);n=len(A);J=directions(prior[2]);k=min(K,n)
                st=time.perf_counter();s,val,nodes=pick(method,A,g,J,k);sel_time=(time.perf_counter()-st)*1000
                # Loss after selection, not revealed to the selector. Same sector for all methods.
                ids=np.concatenate([blocks[j] for j in s if g[j]!=fail]) if any(g[j]!=fail for j in s) else np.array([],int)
                kept=len(ids);pose=register(cloud[ids],prior,segments)
            elapsed=(time.perf_counter()-t)*1000
            if method=='dir_bb' and n and i%10==0:
                st=time.perf_counter();_,v,union_nodes=pick('union_bb',A,g,J,k);check_ms=(time.perf_counter()-st)*1000;gap=abs(v-val)
                if gap>1e-9:raise AssertionError('union and DIR-BB objective mismatch')
            poses[method]=pose;history[method].append(pose.copy());e=pose-truth[i];e[2]=wrap(e[2]);task=np.max(np.abs(directions(cmd[i,2])@e))
            steps.append(dict(scene=data['scene'],seed=seed,condition=condition,method=method,frame=i,truth_x=truth[i,0],truth_y=truth[i,1],truth_yaw=truth[i,2],x=pose[0],y=pose[1],yaw=pose[2],pos_error=float(np.linalg.norm(e[:2])),yaw_error=float(abs(e[2])),task_error=float(task),selection_ms=sel_time,total_ms=elapsed,blocks=n,points_used=kept,erasure=fail,objective=val,nodes=nodes,union_check_ms=check_ms,union_check_nodes=union_nodes,objective_gap=gap))
    rows=[]
    for method,arr in history.items():
        arr=np.array(arr);err=arr[1:,:2]-truth[1:,:2];rpe=np.array([relative(arr[i-1],arr[i])-relative(truth[i-1],truth[i]) for i in range(1,len(arr))]);sub=[s for s in steps if s['method']==method];te=np.array([s['task_error'] for s in sub])
        rows.append(dict(scene=data['scene'],seed=seed,condition=condition,method=method,ate_rmse=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),rpe_translation_rmse=float(np.sqrt(np.mean(np.sum(rpe[:,:2]**2,axis=1)))),yaw_mae_deg=float(np.mean([s['yaw_error'] for s in sub])*180/np.pi),task_rmse=float(np.sqrt(np.mean(te**2))),task_p95=float(np.quantile(te,.95)),task_exceed_015=float(np.mean(te>.15)),final_error=float(np.linalg.norm(err[-1])),mean_total_ms=float(np.mean([s['total_ms'] for s in sub])),mean_select_ms=float(np.mean([s['selection_ms'] for s in sub])),mean_points=float(np.mean([s['points_used'] for s in sub]))))
    return rows,steps

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def aggregate(rows,keys):
    fields=list(rows[0])[4:];result=[]
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        subset=[r for r in rows if tuple(r[k] for k in keys)==key];result.append(dict(zip(keys,key))|{'episodes':len(subset)}|{k:float(np.mean([r[k] for r in subset])) for k in fields})
    return result

def paired(rows):
    rng=np.random.default_rng(1729);out=[]
    for cond in sorted({r['condition'] for r in rows}):
        ix={(r['scene'],r['seed'],r['method']):r for r in rows if r['condition']==cond}; keys=sorted({(s,i) for s,i,m in ix if m=='dir_bb'})
        for method in METHODS:
            if method=='dir_bb' or not all((s,i,method) in ix for s,i in keys):continue
            for metric in ['ate_rmse','task_rmse','task_p95','mean_total_ms','mean_select_ms']:
                delta=np.array([ix[s,i,'dir_bb'][metric]-ix[s,i,method][metric] for s,i in keys]);draw=[]
                for scene in sorted({s for s,i in keys}):
                    d=delta[[j for j,(s,i) in enumerate(keys) if s==scene]];draw.append(d[rng.integers(len(d),size=(3000,len(d)))])
                ci=np.quantile(np.concatenate(draw,axis=1).mean(1),[.025,.975]);out.append(dict(condition=cond,comparison=method,metric=metric,pairs=len(delta),mean_delta=float(delta.mean()),ci_low=float(ci[0]),ci_high=float(ci[1])))
    return out

def plots(out,rows,steps):
    for metric,label in [('task_p95','95th percentile task error (m)'),('mean_total_ms','Mean localization time (ms)')]:
        fig,ax=plt.subplots(figsize=(10,4));conditions=sorted({r['condition'] for r in rows});x=np.arange(len(conditions));width=.8/len(METHODS)
        for j,m in enumerate(METHODS):ax.bar(x+(j-(len(METHODS)-1)/2)*width,[np.mean([r[metric] for r in rows if r['condition']==c and r['method']==m]) for c in conditions],width,label=m)
        ax.set_xticks(x,conditions);ax.set_ylabel(label);ax.legend(ncols=3);fig.tight_layout();fig.savefig(out/(metric+'.png'),dpi=170);plt.close(fig)
    scene=rows[0]['scene'];seed=rows[0]['seed'];cond=rows[0]['condition'];sub=[s for s in steps if (s['scene'],s['seed'],s['condition'])==(scene,seed,cond)];fig,ax=plt.subplots(figsize=(7,5))
    for seg in layout(scene):ax.plot(seg[::2],seg[1::2],color='gray',alpha=.6)
    first=[s for s in sub if s['method']==sub[0]['method']];ax.plot([s['truth_x'] for s in first],[s['truth_y'] for s in first],'k--',label='truth')
    for m in METHODS:
        d=[s for s in sub if s['method']==m];ax.plot([s['x'] for s in d],[s['y'] for s in d],label=m)
    ax.axis('equal');ax.legend();fig.tight_layout();fig.savefig(out/'trajectory_example.png',dpi=170);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',choices=['synthetic','webots'],required=True);p.add_argument('--seeds',type=int,default=10);p.add_argument('--seed-start',type=int,default=62000);p.add_argument('--out',required=True);p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS);args=p.parse_args();assert args.seeds>=1
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False); rows=[];steps=[];checks={};hashes={}
    for scene in NAMES:
        path=ROOT/'data'/f'{args.source}_{scene}.json';raw=path.read_bytes();hashes[scene]=hashlib.sha256(raw).hexdigest();data=json.loads(raw);checks[scene]=validate_dataset(data,args.source,scene)
        for seed in range(args.seed_start,args.seed_start+args.seeds):
            for cond in args.conditions:
                r,s=run_trial(data,seed,cond,METHODS);rows+=r;steps+=s;print(scene,seed,cond,[(x['method'],round(x['task_rmse'],3)) for x in r],flush=True)
    write(out/'episodes.csv',rows);write(out/'steps.csv',steps);write(out/'summary.csv',aggregate(rows,['condition','method']));write(out/'by_scene.csv',aggregate(rows,['scene','condition','method']));write(out/'paired_bootstrap.csv',paired(rows));plots(out,rows,steps)
    checks2=[s for s in steps if np.isfinite(s['objective_gap'])];assert checks2;assert len(rows)==len(NAMES)*args.seeds*len(args.conditions)*len(METHODS);assert all(np.isfinite(r['ate_rmse']) for r in rows);assert max(s['objective_gap'] for s in checks2)<1e-9
    report=dict(source=args.source,seeds=args.seeds,seed_start=args.seed_start,conditions=args.conditions,methods=METHODS,frames_by_scene=checks,sha256=hashes,episodes=len(rows),steps=len(steps),same_matrix_exact_checks=len(checks2),max_objective_gap=max(s['objective_gap'] for s in checks2),python=sys.version,numpy=np.__version__,platform=platform.platform(),budget=K,points_per_block=MAX_POINTS,prior_information=PRIOR.tolist(),limitations='known-map localization; kinematic sensor trajectory; structured erasure after selection; no SLAM or physical robot')
    (out/'config.json').write_text(json.dumps(report,indent=2));print('BENCHMARK_OK',json.dumps(report),flush=True)
if __name__=='__main__':main()
