"""Independent 2D ray caster; deliberately different source label from Webots."""
import argparse,json
import numpy as np
from scenes import ROOT,NAMES,layout,commands

def scan(pose,scene):
    a=np.linspace(-np.pi,np.pi,360,endpoint=False); d=np.c_[np.cos(a+pose[2]),np.sin(a+pose[2])];seg=np.array(layout(scene)).reshape(-1,2,2);p=seg[:,0]-pose[:2];s=seg[:,1]-seg[:,0];cross=lambda u,v:u[...,0]*v[...,1]-u[...,1]*v[...,0]
    den=cross(d[:,None,:],s[None,:,:]);safe=np.where(abs(den)>1e-10,den,np.nan);t=cross(p,s)[None,:]/safe;u=cross(p[None,:,:],d[:,None,:])/safe
    t=np.where((t>.08)&(u>=0)&(u<=1),t,np.inf).min(1);ok=t<15
    return (np.c_[np.cos(a[ok]),np.sin(a[ok])]*t[ok,None]).tolist()

def main(n):
    for scene in NAMES:
        frames=[dict(command=p,truth=p,points=scan(np.array(p),scene)) for p in commands(scene,n)]
        (ROOT/'data'/f'synthetic_{scene}.json').write_text(json.dumps(dict(source='synthetic',scene=scene,frames=frames),allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=80);main(p.parse_args().frames)
