"""Collect fresh Webots scans, validate, benchmark, archive. No fallback to synthetic."""
import argparse,datetime,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
from scenes import ROOT,NAMES

def find_webots(explicit):
    paths=[explicit,os.environ.get('WEBOTS_EXECUTABLE'),shutil.which('webots'),shutil.which('webots.exe')]
    for base in [os.environ.get('WEBOTS_HOME'),os.environ.get('ProgramFiles'),os.environ.get('ProgramFiles(x86)'),'/usr/local','/opt','/usr']:
        if not base:continue
        for rel in ['webots.exe','webots','bin/webots','Webots/webots.exe','Webots/msys64/mingw64/bin/webots.exe','Webots/bin/webots.exe','webots/webots','webots/bin/webots']:
            paths.append(str(Path(base)/rel))
    for p in paths:
        if p and Path(p).is_file():return str(Path(p).resolve())
    raise SystemExit('Webots not found. Install Webots R2025a or later. Run run_webots.py --webots "C:\\path\\webots.exe".')

def main():
    p=argparse.ArgumentParser();p.add_argument('--webots');p.add_argument('--frames',type=int,default=60);p.add_argument('--seeds',type=int,default=3);p.add_argument('--scale-frames',type=int,default=1);p.add_argument('--seed-start',type=int,default=72000);args=p.parse_args();assert args.frames>=20 and args.seeds>0 and args.scale_frames>=1
    exe=find_webots(args.webots);stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');base=ROOT/'results'/('webots_'+stamp);base.mkdir(parents=True,exist_ok=False);env=os.environ.copy();env.update(DIRBB_FRAMES=str(args.frames),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for scene in NAMES:
        dst=ROOT/'data'/f'webots_{scene}.json';dst.unlink(missing_ok=True);log=base/f'capture_{scene}.log';print('Capturing',scene,flush=True)
        with log.open('w',encoding='utf-8') as f:
            r=subprocess.run([exe,'--batch','--mode=fast','--stdout','--stderr',str(ROOT/'worlds'/f'{scene}.wbt')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
        if r.returncode!=0 or not dst.exists():raise RuntimeError(f'Capture failed in {scene}. Inspect {log}')
        d=json.loads(dst.read_text());assert d['source']=='webots' and d['scene']==scene and len(d['frames'])==args.frames
        shutil.copy2(dst,base/dst.name)
    print('Running localization benchmark...',flush=True)
    subprocess.run([sys.executable,str(ROOT/'benchmark.py'),'--source','webots','--seeds',str(args.seeds),'--seed-start',str(args.seed_start),'--out',str(base/'benchmark')],cwd=ROOT,env=env,check=True)
    print('Running exact scaling comparison...',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scaling.py'),'--source','webots','--out',str(base/'benchmark'),'--frames-per-scene',str(args.scale_frames)],cwd=ROOT,env=env,check=True)
    for name in ['benchmark.py','scaling.py','search.py','scenes.py','requirements.txt']:shutil.copy2(ROOT/name,base/name)
    shutil.copytree(ROOT/'worlds',base/'worlds');shutil.copytree(ROOT/'controllers',base/'controllers',ignore=shutil.ignore_patterns('__pycache__'))
    (base/'execution.json').write_text(json.dumps(vars(args)|{'webots_executable':exe,'source':'webots'},indent=2))
    archive=ROOT/f'validation_webots_{stamp}.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in base.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(base))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('VALIDATION_COMPLETE:',archive,flush=True)
if __name__=='__main__':main()
