"""Raw CARMEN front-laser logs. Geometry-only benchmark; no pose ground truth.
Official links from https://www.ipb.uni-bonn.de/datasets/ (raw, not corrected logs).
"""
import gzip, hashlib, json, urllib.request
from pathlib import Path
import numpy as np
from benchmark import PRIOR, SIGMA, directions

BASE='https://www2.informatik.uni-freiburg.de/~stachnis/datasets/datasets/'
DATASETS={
 'aces3_austin':('aces_publicb.log.gz',BASE+'aces/aces_publicb.log.gz','Patrick Beeson'),
 'mit_csail':('csail-oldcarmen.log.gz',BASE+'csail/csail-oldcarmen.log.gz','Cyrill Stachniss'),
 'intel_lab':('intel.log.gz',BASE+'intel-lab/intel.log.gz','Dirk Haehnel'),
 'freiburg_079':('fr079-complete.log.gz',BASE+'fr079/fr079-complete.log.gz','Cyrill Stachniss'),
}

# Alternate archive records are explicitly named; do not claim byte identity with
# Freiburg's older raw logs. MIT repository publishes compressed-file MD5s.
# The GitHub copy is a third-party raw CARMEN mirror (not publisher-verified).
SOURCES={
 'aces3_austin':[
  ('aces.clf.txt','https://raw.githubusercontent.com/atiwari1704/AGV-TASK/main/TASK_5/aces.clf.txt',None,'third-party CARMEN mirror (Git blob verified)'),
  ('aces.clf','https://www.ais.uni-bonn.de/~holz/spmicp/files/aces.clf',None,'Bonn SPM-ICP original logfile'),
 ],
 'mit_csail':[
  ('mit-csail-3rd-floor-2005-12-17-run4.flaser.log.gz','https://dspace.mit.edu/bitstreams/16bd6d2c-f8b9-419c-9274-2eb254b6ca1e/download','5a119ad29f58fb338ee1e5c54edfbb5a','MIT archive'),
 ],
 'intel_lab':[
  ('intel.clf','https://raw.githubusercontent.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/master/DataSet/RawData/intel.clf',None,'third-party CARMEN mirror'),
 ],
 'freiburg_079':[
  ('fr079.log.gz','https://dspace.mit.edu/bitstreams/00c362cb-47de-4d02-ae06-3814c038c1ea/download','2a7c39b7eacaecd70cf400b9d8f2cb55','MIT archive'),
  ('fr079.clf','https://raw.githubusercontent.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/master/DataSet/RawData/fr079.clf',None,'third-party CARMEN mirror'),
 ],
}
for _name,(_filename,_url,_credit) in DATASETS.items():
    SOURCES[_name].append((_filename,_url,None,'original Freiburg server'))

MAX_DOWNLOAD=150*1024*1024
DEFAULT_DATASETS=('intel_lab','freiburg_079','aces3_austin')
# GitHub blob identity obtained from the public repository API, not a publisher checksum.
GIT_BLOBS={'https://raw.githubusercontent.com/atiwari1704/AGV-TASK/main/TASK_5/aces.clf.txt':'927abe930a19e2b08469e28259f0bf861d0fd8c0'}

def verify_blob(path,url):
    expected=GIT_BLOBS.get(url)
    if expected is None:return None
    path=Path(path); h=hashlib.sha1(usedforsecurity=False)
    h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    if h.hexdigest()!=expected:raise ValueError('Git blob checksum mismatch')
    return expected


def verify_checksum(path,expected):
    if expected is None:return
    h=hashlib.md5(usedforsecurity=False) # publisher's integrity checksum, not cryptographic authentication
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    if h.hexdigest()!=expected:raise ValueError('published MD5 checksum mismatch')

def download(url,part):
    req=urllib.request.Request(url,headers={'User-Agent':'DIRBB research benchmark/1.0','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=15) as r,part.open('wb') as f:
        count=0
        while True:
            b=r.read(1024*1024)
            if not b:break
            count+=len(b)
            if count>MAX_DOWNLOAD:raise ValueError('download exceeds 150 MiB limit')
            f.write(b)
        if not count:raise ValueError('empty response')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def parse_scan(line):
    t=line.split()
    if not t or t[0] not in ('FLASER','ROBOTLASER1'):return None
    kind=t[0]
    if kind=='FLASER':
        n=int(t[1]); start=2; max_range=30.
        if not 90<=n<=10000:raise ValueError('invalid beam count')
        angles=np.linspace(-np.pi/2,np.pi/2,n)
    else:
        # ROBOTLASER1 laser_type start_angle fov angular_resolution max_range accuracy remission_mode n ranges...
        n=int(t[8]); start=9; a0,fov,step,max_range=map(float,t[2:6])
        if not 90<=n<=10000:raise ValueError('invalid beam count')
        angles=a0+step*np.arange(n)
        if not (0<fov<=2*np.pi+.1 and 0<step<.2 and 0<max_range and abs((n-1)*step-fov)<=max(2*step,.03)):raise ValueError('invalid ROBOTLASER1 angular metadata')
    if not 90<=n<=10000 or len(t)<start+n:raise ValueError('invalid beam count')
    r=np.asarray(t[start:start+n],float); valid=np.isfinite(r)&(r>.08)&(r<min(max_range,30.))
    if valid.sum()<10:raise ValueError('insufficient valid returns')
    p=np.full((n,2),np.nan);p[valid]=r[valid,None]*np.c_[np.cos(angles[valid]),np.sin(angles[valid])]
    return kind,p,valid,angles

def iter_scans(path,stats=None):
    path=Path(path)
    with path.open('rb') as f:gz=f.read(2)==b'\x1f\x8b'
    op=gzip.open if gz else open
    with op(path,'rt',encoding='utf-8',errors='replace') as f:
        for ln,line in enumerate(f,1):
            if not line.startswith(('FLASER ','ROBOTLASER1 ')):continue
            if stats is not None:stats['front_records']+=1
            try:scan=parse_scan(line)
            except (ValueError,IndexError,OverflowError):
                if stats is not None:stats['rejected_records']+=1
                continue
            if scan is not None:
                if stats is not None:stats[scan[0]]+=1
                yield ln,*scan

def inspect_log(path):
    stats=dict(front_records=0,rejected_records=0,FLASER=0,ROBOTLASER1=0)
    for _ in iter_scans(path,stats):pass # reads to EOF, including gzip CRC
    if stats['FLASER']+stats['ROBOTLASER1']<2:raise ValueError(f'{path}: no usable raw front scans')
    # Never double-count logs containing both equivalent streams.
    kind='ROBOTLASER1' if stats['ROBOTLASER1']>=stats['FLASER'] else 'FLASER'
    return stats,kind

def acquire(name,cache,offline=False):
    _,official_url,credit=DATASETS[name];cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    errors=[]
    def validate(path,spec,origin):
        filename,url,expected,provider=spec
        # For a manually decompressed file, the archive checksum is not applicable.
        check=expected if path.name==filename else None
        verify_checksum(path,check)
        blob=verify_blob(path,url)
        stats,kind=inspect_log(path)
        return path,dict(dataset=name,filename=path.name,official_url=official_url,
          source_url=url,source_provider=provider,source=origin,credit=credit,
          published_md5=check,md5_verified=bool(check),git_blob_sha1=blob,sha256=digest(path),
          bytes=path.stat().st_size,selected_stream=kind,**stats)
    # Check all cached alternatives before making any network request.
    for spec in SOURCES[name]:
        filename,url,expected,provider=spec
        for path in dict.fromkeys((cache/filename,cache/filename.removesuffix('.gz'))):
            if not path.is_file():continue
            try:
                return validate(path,spec,'cached_or_manual')
            except Exception as e:
                errors.append(f'{path.name}: {e}');print(f'Invalid cached file: {path.name}: {e}',flush=True)
    if not offline:
        for spec in SOURCES[name]:
            filename,url,expected,provider=spec;path=cache/filename
            part=cache/(filename+'.part')
            print(f'Trying {name}: {provider}: {url}',flush=True)
            try:
                download(url,part);verify_checksum(part,expected);verify_blob(part,url);inspect_log(part)
                part.replace(path)
                return validate(path,spec,'downloaded_official_url' if provider=='original Freiburg server' else 'downloaded_alternative_url')
            except Exception as e:
                part.unlink(missing_ok=True);errors.append(f'{provider}: {e}');print(f'Source failed: {e}',flush=True)
    instructions='\n'.join(f'  {fn}: {url}' for fn,url,_,_ in SOURCES[name])
    raise RuntimeError(f'No valid data for {name}. Save one listed file in {cache} and use --offline.\n{instructions}\nErrors: '+('; '.join(errors) or 'no cached files'))

def sample(path,meta,frames):
    kind=meta['selected_stream'];n=meta[kind]
    if frames>n:raise ValueError(f'{path}: requested {frames} scans, only {n} usable')
    # Predetermined, equally spaced interior records; no performance-based sampling.
    ids=set(np.floor((np.arange(frames)+.5)*n/frames).astype(int).tolist())
    if len(ids)!=frames:raise ValueError('sampling produced duplicates')
    ix=0
    for ln,k,p,valid,angles in iter_scans(path):
        if k!=kind:continue
        if ix in ids:yield ix,ln,p,valid,angles
        ix+=1

def information(p,valid,bins):
    # Adjacent-ray tangent on the raw scan, in the sensor frame. Reject discontinuities.
    tang=p[2:]-p[:-2];length=np.linalg.norm(tang,axis=1)
    ok=valid[:-2]&valid[1:-1]&valid[2:]&np.isfinite(length)&(length>.015)&(length<.8)
    ids=np.flatnonzero(ok); h=np.zeros((len(p),3)); normal=tang[ids,::-1]*[-1,1]/length[ids,None]
    h[ids+1]=np.c_[normal,-normal[:,0]*p[ids+1,1]+normal[:,1]*p[ids+1,0]]
    # Equal cost (two real points per block), four contiguous angular failure groups.
    bn=np.minimum(np.arange(len(p))*bins//len(p),bins-1); eligible=np.zeros(len(p),bool);eligible[ids+1]=True
    A=[];g=[];blocks=[];sector=[]
    for b in range(bins):
        z=np.flatnonzero((bn==b)&eligible)
        if len(z)<2:continue
        z=z[[0,-1]];H=h[z];A.append(H.T@H/SIGMA**2);g.append(b*4//bins);blocks.append(z);sector.append(b)
    return np.asarray(A).reshape(-1,3,3),PRIOR.copy(),directions(0),np.asarray(g,int),np.asarray(blocks,int).reshape(-1,2),np.asarray(sector,int)
