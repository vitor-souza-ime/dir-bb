"""Run reproducible replay and archive results; no fresh Webots capture needed."""
import argparse,datetime,hashlib,json,os,platform,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=4);p.add_argument('--repeats',type=int,default=2);p.add_argument('--seeds',type=int,default=1);p.add_argument('--oa-seconds',type=float,default=2.);a=p.parse_args()
 if min(a.frames,a.repeats,a.seeds)<1 or a.frames>40 or a.oa_seconds<=0:p.error('invalid protocol')
 stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ROOT/'results'/('validation_v3_'+stamp);out.mkdir(parents=True,exist_ok=False);env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 def run(name,cmd):
  with (out/(name+'.log')).open('w',encoding='utf-8') as log:
   proc=subprocess.Popen([sys.executable,*cmd],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
   for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
   if proc.wait()!=0:raise RuntimeError(f'{name} failed; inspect {log.name}')
 run('tests',['-m','unittest','discover','-s','tests','-v']);run('search',['compare_v3.py','--out',str(out/'search'),'--frames',str(a.frames),'--repeats',str(a.repeats)]);run('oa',['compare_oa.py','--out',str(out/'oa'),'--frames','2','--seconds',str(a.oa_seconds)]);run('localization',['replay_localization.py','--out',str(out/'localization'),'--seeds',str(a.seeds)])
 import csv
 def count(path):
  with path.open(encoding='utf-8',newline='') as f:return len(list(csv.DictReader(f)))
 assert count(out/'search'/'paired.csv')==3*3*2*a.frames;assert count(out/'oa'/'oa.csv')==6;assert count(out/'localization'/'episodes.csv')==3*4*4*a.seeds
 files=['search.py','search_v3.py','outer_approx.py','benchmark.py','compare_v3.py','compare_oa.py','replay_localization.py','run_v3.py','scenes.py','requirements.txt']
 (out/'execution.json').write_text(json.dumps(dict(status='completed',protocol=vars(a),source='replay of user Webots scans; no new capture',platform=platform.platform(),python=sys.version,code_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}),indent=2))
 z=ROOT/('validation_dirbb_v3_'+stamp+'.zip')
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as arc:
  for f in sorted(out.rglob('*')):
   if f.is_file():arc.write(f,f.relative_to(out))
  for f in files:arc.write(ROOT/f,'code/'+f)
 with zipfile.ZipFile(z) as arc:assert arc.testzip() is None
 print('VALIDATION_OK',z,flush=True)
if __name__=='__main__':main()
