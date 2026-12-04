import argparse,json,time
from pathlib import Path
import numpy as np
from outer_approx import solve_oa
from search_v3 import solve
from benchmark import groups,directions,PRIOR,write,validate_dataset
from scenes import ROOT,NAMES,layout

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--frames',type=int,default=2);p.add_argument('--seconds',type=float,default=2.);args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=False,parents=True);rows=[]
 for scene in NAMES:
  data=json.loads((ROOT/'data'/f'webots_{scene}.json').read_text());validate_dataset(data,'webots',scene)
  for i in np.linspace(10,len(data['frames'])-11,args.frames,dtype=int):
   f=data['frames'][i];p=np.array(f['command']);J=directions(p[2]);cloud=np.array(f['points']);_,A,g=groups(cloud,p,np.array(layout(scene)).reshape(-1,2,2),24,5);k=min(8,len(A));t=time.perf_counter();v,s,st=solve(A,PRIOR,J,g,k);dt=time.perf_counter()-t;w,ss,meta=solve_oa(A,PRIOR,J,g,k,args.seconds);assert meta['lower_bound']<=v+1e-9 and w>=v-1e-9;rows.append(dict(scene=scene,frame=int(i),n=len(A),k=k,dirbb_objective=v,dirbb_ms=dt*1000,oa_objective=w,oa_ms=meta['seconds']*1000,oa_lower_bound=meta['lower_bound'],oa_relative_gap=meta['relative_gap'],oa_status=meta['status'],oa_iterations=meta['iterations'],oa_objective_gap=(w-v)/v));write(out/'oa.csv',rows);print(scene,i,rows[-1],flush=True)
 print('OA_OK',len(rows))
if __name__=='__main__':main()
