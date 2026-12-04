"""Optional real 2D raw CARMEN scans (FLASER only). No ground-truth claim.
Build point-to-line Jacobians from adjacent rays within each scan at identity.
This evaluates selection on real scan geometry, NOT registration or localization accuracy.
"""
import gzip,hashlib
from pathlib import Path
import numpy as np
from benchmark import PRIOR,directions,SIGMA


def iter_flaser(path):
    path=Path(path);op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8',errors='replace') as f:
        for ln,line in enumerate(f,1):
            tok=line.split()
            if not tok or tok[0]!='FLASER':continue
            try:
                n=int(tok[1]);r=np.asarray(tok[2:2+n],float)
                if n<90 or len(r)!=n:continue
                # Old CARMEN FLASER convention: 180-degree front laser. Dataset-specific
                # assumption, documented; use only standard 180-degree FLASER logs.
                a=np.linspace(-np.pi/2,np.pi/2,n);p=r[:,None]*np.c_[np.cos(a),np.sin(a)]
                valid=np.isfinite(r)&(r>.08)&(r<30)
                yield ln,p,valid
            except (ValueError,IndexError):continue


def information(p,valid,bins):
    tang=p[2:]-p[:-2];length=np.linalg.norm(tang,axis=1);ok=valid[:-2]&valid[1:-1]&valid[2:]&(length>.015)&(length<.8)
    norm=tang[:,::-1]*[-1,1]/np.maximum(length[:,None],1e-12);h=np.c_[norm,-norm[:,0]*p[1:-1,1]+norm[:,1]*p[1:-1,0]]
    idx=np.arange(1,len(p)-1);bn=np.minimum(idx*bins//len(p),bins-1);A=[];g=[]
    for b in range(bins):
        ids=np.flatnonzero((bn==b)&ok)
        if len(ids)<2:continue
        # Two points per angular bin, equal block cost, no interpolation.
        ids=ids[[0,-1]];A.append(h[ids].T@h[ids]/SIGMA**2);g.append(b*4//bins)
    return np.asarray(A).reshape(-1,3,3),PRIOR,directions(0),np.asarray(g,int)


def real_cases(paths,frames,sizes,budgets):
    for path in paths:
        path=Path(path);digest=hashlib.sha256(path.read_bytes()).hexdigest();scans=list(iter_flaser(path))
        if len(scans)<frames:raise ValueError(f'{path}: insufficient valid FLASER records')
        for ix in np.linspace(0,len(scans)-1,frames,dtype=int):
            ln,p,valid=scans[ix]
            for nb in sizes:
                A,I,J,g=information(p,valid,nb)
                for k in budgets:
                    if len(A)<k:continue
                    yield dict(source='real_flaser_geometry',scene=path.name,frame=int(ln),nominal_blocks=nb,n=len(A),k=k,sha256=digest,case=f'real:{path.name}:{ln}:{nb}:{k}'),A,I,J,g
