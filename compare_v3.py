"""Paired replay of Webots scans; no ground truth in information matrices."""
import argparse,json,time,platform,hashlib,sys
from pathlib import Path
import numpy as np
from search import exact_batch,objective
from search_v3 import solve
from benchmark import groups,directions,PRIOR,validate_dataset,write
from scenes import ROOT,NAMES,layout

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',default='results/v3_replay');p.add_argument('--frames',type=int,default=4);p.add_argument('--sizes',type=int,nargs='+',default=[12,24]);p.add_argument('--repeats',type=int,default=2);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False);rows=[];hashes={};methods=['v02','v03_fast','v03_joint']
 for scene in NAMES:
  path=ROOT/'data'/f'webots_{scene}.json';raw=path.read_bytes();hashes[scene]=hashlib.sha256(raw).hexdigest();data=json.loads(raw);validate_dataset(data,'webots',scene);segments=np.array(layout(scene)).reshape(-1,2,2)
  for i in np.linspace(7,len(data['frames'])-8,args.frames,dtype=int):
   f=data['frames'][i];rng=np.random.default_rng(873921+int(i));cloud=np.array(f['points'])+rng.normal(0,.025,np.array(f['points']).shape);prior=np.array(f['command'])+rng.normal(0,[.065,.065,.025]);J=directions(prior[2])
   for nb in args.sizes:
    k0={12:6,16:5,24:8,32:8,48:8,64:8}[nb];_,A,g=groups(cloud,prior,segments,nb,3 if nb>=32 else 5);n=len(A);k=min(k0,n);assert k>0
    values={};times={m:[] for m in methods};stats={};sets={}
    for rep in range(args.repeats):
     order=list(times);rng.shuffle(order)
     for m in order:
      t=time.perf_counter();v,s,st=exact_batch(A,PRIOR,J,g,k) if m=='v02' else solve(A,PRIOR,J,g,k,'joint' if m=='v03_joint' else 'fast');times[m].append((time.perf_counter()-t)*1000);values[m]=float(v);stats[m]=st;sets[m]=s.tolist();assert len(s)==k and len(set(s))==k;assert np.isclose(v,objective(s[None],A,PRIOR,J,g)[0],rtol=1e-9,atol=1e-12)
    assert np.allclose(list(values.values()),values['v02'],rtol=1e-9,atol=1e-12),values
    for m in methods:rows.append(dict(scene=scene,frame=int(i),nominal_blocks=nb,n=n,k=k,method=m,objective=values[m],ms=float(np.median(times[m])),all_ms=json.dumps(times[m]),subset=json.dumps(sets[m]),**stats[m]))
    write(out/'paired.csv',rows);print(scene,i,nb,n,[(m,round(np.median(times[m]),2),stats[m]['nodes']) for m in methods],flush=True)
 summary=[]
 for nb in args.sizes:
  base=[r for r in rows if r['nominal_blocks']==nb and r['method']=='v02']
  for m in methods:
   rr=[r for r in rows if r['nominal_blocks']==nb and r['method']==m];speed=np.array([b['ms']/r['ms'] for b,r in zip(base,rr)]);summary.append(dict(nominal_blocks=nb,method=m,instances=len(rr),mean_ms=float(np.mean([r['ms'] for r in rr])),median_paired_speedup=float(np.median(speed)),geomean_paired_speedup=float(np.exp(np.log(speed).mean())),wins=int((speed>1).sum()),mean_nodes=float(np.mean([r['nodes'] for r in rr])),max_abs_objective_delta=max(abs(b['objective']-r['objective']) for b,r in zip(base,rr))))
 write(out/'summary.csv',summary);(out/'config.json').write_text(json.dumps(dict(source='recorded Webots scans from user, replay only',sha256=hashes,frames=args.frames,sizes=args.sizes,repeats=args.repeats,python=sys.version,numpy=np.__version__,platform=platform.platform(),instances=len(rows)//3),indent=2));print('REPLAY_OK',len(rows)//3,flush=True)
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots();x=np.arange(len(args.sizes));w=.25
 for j,m in enumerate(methods):ax.bar(x+(j-1)*w,[r['mean_ms'] for r in summary if r['method']==m],w,label=m)
 ax.set_xticks(x,args.sizes);ax.set_xlabel('Nominal candidate blocks');ax.set_ylabel('Mean median runtime (ms)');ax.legend();fig.tight_layout();fig.savefig(out/'runtime.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
