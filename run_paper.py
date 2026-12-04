"""One-command pipeline with logs and source/data hashes; no success on partial run."""
import argparse,datetime,hashlib,json,os,platform,subprocess,sys,zipfile,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');p.add_argument('--frames',type=int,default=6);p.add_argument('--seconds',type=float,default=3);p.add_argument('--repeats',type=int,default=2);p.add_argument('--synthetic',type=int,default=12);p.add_argument('--seeds',type=int,default=3);p.add_argument('--carmen',nargs='*',default=[]);a=p.parse_args()
 if a.quick:a.frames=1;a.seconds=1;a.repeats=1;a.synthetic=1;a.seeds=1
 if not 1<=a.frames<=50 or min(a.seconds,a.repeats,a.seeds)<=0 or a.synthetic<0:p.error('invalid protocol')
 stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ROOT/'results'/('paper_v4_'+stamp);out.mkdir(parents=True,exist_ok=False);env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
 def run(name,cmd):
  with (out/(name+'.log')).open('w',encoding='utf-8') as log:
   proc=subprocess.Popen([sys.executable,*cmd],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
   for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
   if proc.wait()!=0:raise RuntimeError(f'{name} failed; inspect {log.name}')
 run('tests',['-m','unittest','discover','-s','tests','-v'])
 run('optimization',['paper_benchmark.py','--out',str(out/'optimization'),'--frames',str(a.frames),'--seconds',str(a.seconds),'--repeats',str(a.repeats),'--synthetic',str(a.synthetic),'--budgets',*(['8'] if a.quick else ['6','8']),'--carmen',*a.carmen])
 run('localization',['replay_localization_v4.py','--out',str(out/'localization'),'--seeds',str(a.seeds),*(['--smoke'] if a.quick else [])])
 # Independent verification of all recorded feasible values, bounds and per-instance coverage.
 run('audit',['audit_results.py',str(out/'optimization')])
 files=[f for f in ROOT.glob('*.py')]+list((ROOT/'tests').glob('*.py'))+[ROOT/'requirements.txt',ROOT/'README.md',ROOT/'docs'/'MATHEMATICAL_METHOD.md']
 def hashfile(f):return hashlib.sha256(f.read_bytes()).hexdigest()
 (out/'execution.json').write_text(json.dumps(dict(status='completed',profile='quick' if a.quick else 'paper',protocol=vars(a),platform=platform.platform(),python=sys.version,code_sha256={str(f.relative_to(ROOT)):hashfile(f) for f in files},webots_sha256={f.name:hashfile(f) for f in (ROOT/'data').glob('webots_*.json')}),indent=2))
 z=ROOT/('validation_dirbb_paper_'+stamp+'.zip')
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as arc:
  for f in sorted(out.rglob('*')):
   if f.is_file():arc.write(f,f.relative_to(out))
  for f in files:arc.write(f,'code/'+str(f.relative_to(ROOT)))
 with zipfile.ZipFile(z) as arc:assert arc.testzip() is None
 print('VALIDATION_OK',z,flush=True)
if __name__=='__main__':main()
