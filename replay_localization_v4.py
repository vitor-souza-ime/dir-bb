"""Localization secondary experiment. Reuses original known-map benchmark protocol."""
import argparse,json
from pathlib import Path
import numpy as np
from benchmark import run_trial,validate_dataset,write,aggregate,CONDITIONS
from scenes import ROOT,NAMES

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,default=3);p.add_argument('--seed-start',type=int,default=99000);p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=False,parents=True);rows=[];steps=[];methods=['robust_greedy','dir_bb','dir_bb_v3','dir_bb_v4','full_scan'];scenes=NAMES[:1] if a.smoke else NAMES;conditions=['sector_loss'] if a.smoke else CONDITIONS
 for scene in scenes:
  data=json.loads((ROOT/'data'/f'webots_{scene}.json').read_text());validate_dataset(data,'webots',scene)
  if a.smoke:data['frames']=data['frames'][:12]
  for seed in range(a.seed_start,a.seed_start+a.seeds):
   for cond in conditions:
    r,s=run_trial(data,seed,cond,methods);rows+=r;steps+=s;print(scene,seed,cond,flush=True)
 write(out/'episodes.csv',rows);write(out/'steps.csv',steps);write(out/'summary.csv',aggregate(rows,['method']));write(out/'by_condition.csv',aggregate(rows,['condition','method']));pair=[]
 for key in sorted({(r['scene'],r['seed'],r['condition']) for r in rows}):
  rr={r['method']:r for r in rows if (r['scene'],r['seed'],r['condition'])==key}
  for m in methods:
   if m=='dir_bb_v4':continue
   x=rr[m];y=rr['dir_bb_v4'];pair.append(dict(scene=key[0],seed=key[1],condition=key[2],comparison=m,ate_delta=y['ate_rmse']-x['ate_rmse'],task_delta=y['task_rmse']-x['task_rmse'],total_ms_delta=y['mean_total_ms']-x['mean_total_ms'],select_ms_delta=y['mean_select_ms']-x['mean_select_ms']))
 write(out/'paired.csv',pair);assert len(rows)==len(scenes)*len(conditions)*len(methods)*a.seeds;assert all(np.isfinite(r['ate_rmse']) for r in rows)
 (out/'config.json').write_text(json.dumps(dict(protocol=vars(a),episodes=len(rows),steps=len(steps),source='Webots replay, known map, loss after selection, 12 bins'),indent=2));print('LOCALIZATION_OK',len(rows),len(steps),flush=True)
if __name__=='__main__':main()
