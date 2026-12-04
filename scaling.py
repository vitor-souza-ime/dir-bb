"""Paired exact-optimizer comparison on matrices built from actual recorded scans.
Runtime includes common greedy initialization; no ground truth as estimator input.
"""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
from scenes import ROOT,NAMES,layout
from benchmark import groups,directions,PRIOR,write,validate_dataset
from search import objective,exact_batch

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',choices=['synthetic','webots'],required=True);p.add_argument('--out',required=True);p.add_argument('--frames-per-scene',type=int,default=1);args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True);rows=[];rng=np.random.default_rng(887611)
    for scene in NAMES:
        data=json.loads((ROOT/'data'/f'{args.source}_{scene}.json').read_text());validate_dataset(data,args.source,scene);segments=np.array(layout(scene)).reshape(-1,2,2)
        for i in np.linspace(3,len(data['frames'])-4,args.frames_per_scene,dtype=int):
            f=data['frames'][i];cloud=np.array(f['points']);cloud+=rng.normal(0,.025,cloud.shape);prior=np.array(f['command'])+rng.normal(0,[.065,.065,.025]);J=directions(prior[2])
            for nb,k in [(12,4),(16,5),(24,8)]:
                _,A,g=groups(cloud,prior,segments,nb,5);n=len(A);k=min(k,n);assert n>=k>0;vals={}
                for mode in ['greedy','union','directional','enumeration']:
                    t=time.perf_counter()
                    if mode=='enumeration':
                        best=np.inf;iterator=itertools.combinations(range(n),k);count=0
                        while True:
                            ss=np.array(list(itertools.islice(iterator,4096)))
                            if not len(ss):break
                            count+=len(ss);best=min(best,objective(ss,A,PRIOR,J,g).min())
                        v=best;st=dict(nodes=count,leaves=count,heuristic_evals=0)
                    else:v,s,st=exact_batch(A,PRIOR,J,g,k,mode)
                    vals[mode]=v;rows.append(dict(scene=scene,frame=int(i),nominal_blocks=nb,n=n,k=k,method=mode,objective=float(v),ms=(time.perf_counter()-t)*1000,**st))
                assert abs(vals['union']-vals['enumeration'])<1e-9 and abs(vals['directional']-vals['enumeration'])<1e-9
                print(scene,i,nb,n,k,[(r['method'],round(r['ms'],3)) for r in rows[-4:]],flush=True)
                write(out/'scaling_partial.csv',rows)
    write(out/'scaling.csv',rows)
    summary=[]
    for nb in [12,16,24]:
        for m in ['greedy','union','directional','enumeration']:
            rr=[r for r in rows if r['nominal_blocks']==nb and r['method']==m];summary.append(dict(nominal_blocks=nb,method=m,instances=len(rr),mean_actual_n=float(np.mean([r['n'] for r in rr])),mean_ms=float(np.mean([r['ms'] for r in rr])),mean_nodes=float(np.mean([r['nodes'] for r in rr])),mean_objective=float(np.mean([r['objective'] for r in rr]))))
    write(out/'scaling_summary.csv',summary);print('SCALING_OK',len(rows)//4,'instances')
if __name__=='__main__':main()
