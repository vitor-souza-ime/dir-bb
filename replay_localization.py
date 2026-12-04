"""End-to-end known-map localization replay with identical perturbations."""
import argparse,json
from pathlib import Path
import numpy as np
from benchmark import run_trial,validate_dataset,write,aggregate,CONDITIONS
from scenes import ROOT,NAMES

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,default=2);p.add_argument('--seed-start',type=int,default=90500);args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=False,parents=True);rows=[];steps=[];methods=['robust_greedy','dir_bb','dir_bb_v3','full_scan']
 for scene in NAMES:
  data=json.loads((ROOT/'data'/f'webots_{scene}.json').read_text());validate_dataset(data,'webots',scene)
  for seed in range(args.seed_start,args.seed_start+args.seeds):
   for cond in CONDITIONS:
    r,s=run_trial(data,seed,cond,methods);rows+=r;steps+=s;print(scene,seed,cond,flush=True)
 write(out/'episodes.csv',rows);write(out/'steps.csv',steps);write(out/'summary.csv',aggregate(rows,['method']));write(out/'by_condition.csv',aggregate(rows,['condition','method']));pair=[]
 for key in sorted({(r['scene'],r['seed'],r['condition']) for r in rows}):
  rr={r['method']:r for r in rows if (r['scene'],r['seed'],r['condition'])==key};a=rr['dir_bb'];b=rr['dir_bb_v3'];pair.append(dict(scene=key[0],seed=key[1],condition=key[2],ate_delta=b['ate_rmse']-a['ate_rmse'],task_delta=b['task_rmse']-a['task_rmse'],total_ms_delta=b['mean_total_ms']-a['mean_total_ms'],select_ms_delta=b['mean_select_ms']-a['mean_select_ms']))
 write(out/'paired.csv',pair);print('LOCALIZATION_OK',len(rows),len(steps),flush=True)
if __name__=='__main__':main()
