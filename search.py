"""Exact minimax subset selection with budget-aware directional lower bounds."""
import numpy as np,itertools,time,csv
from pathlib import Path

def objective(sets,A,I,J,g):
    blocks=np.stack([A*(g!=f)[:,None,None] for f in range(max(g)+1)])
    P=np.linalg.inv(I+blocks[:,sets].sum(axis=-3)) # F,B,3,3
    return np.einsum('ti,fbij,tj->fbt',J,P,J).max(axis=(0,2))

def exact_batch(A,I,J,g,k,mode='directional',chunk=512):
    n=len(A);F=max(g)+1;T=len(J)
    if not 0<k<=n: raise ValueError('invalid subset budget')
    if k==n:
        s=np.arange(n);return objective(s[None],A,I,J,g)[0],s,dict(nodes=1,leaves=1,heuristic_evals=1)
    blocks=np.stack([A*(g!=f)[:,None,None] for f in range(F)])
    # greedy deletion / exchange gives valid incumbent
    s=np.arange(n);ev=0
    while len(s)>k:
        opts=np.array([np.delete(s,i) for i in range(len(s))]);vv=objective(opts,A,I,J,g);ev+=len(opts);s=opts[vv.argmin()]
    best=objective(s[None],A,I,J,g)[0];ev+=1
    while True:
        opts=np.array([np.sort(np.r_[np.delete(s,i),j]) for i in range(k) for j in range(n) if j not in s]);vv=objective(opts,A,I,J,g);ev+=len(opts);i=vv.argmin()
        if vv[i]>=best-1e-13:break
        best=vv[i];s=opts[i]
    incumbent=s.copy();tested=0;nodes=0
    if mode=='greedy': return best,incumbent,dict(nodes=0,leaves=0,heuristic_evals=ev)
    # suffix sums of information matrices
    suffix=np.concatenate([np.cumsum(blocks[:,::-1],axis=1)[:,::-1],np.zeros((F,1,3,3))],axis=1)
    front=np.empty((1,0),dtype=int)
    for depth in range(k+1):
        keep=[];q=k-depth
        for i in range(0,len(front),chunk):
            S=front[i:i+chunk];B=len(S);start=S[:,-1]+1 if depth else np.zeros(B,dtype=int);nodes+=B
            Ip=I+blocks[:,S].sum(axis=-3);R=suffix[:,start];total=Ip+R
            if q==0:
                vals=np.einsum('ti,fbij,tj->fbt',J,np.linalg.inv(Ip),J).max(axis=(0,2));tested+=B;b=vals.argmin()
                if vals[b]<best:best=vals[b];incumbent=S[b].copy()
                continue
            bound=np.einsum('ti,fbij,tj->fbt',J,np.linalg.inv(total),J).max(axis=(0,2))
            if mode=='directional':
                # choose test directions from fractional relaxation, valid regardless of choice of v
                frac=q/(n-start); V=np.einsum('fbij,tj->fbti',np.linalg.inv(Ip+R*frac[None,:,None,None]),J)
                nom=np.einsum('ti,fbti->fbt',J,V)**2
                base=np.einsum('fbti,fbij,fbtj->fbt',V,Ip,V)
                gain=np.einsum('fbti,fnij,fbtj->fbtn',V,blocks,V)
                gain=np.where(np.arange(n)[None,None,None,:]>=start[None,:,None,None],gain,0.)
                top=np.partition(gain,n-q,axis=-1)[...,-q:].sum(-1)
                bound=np.maximum(bound,(nom/(base+top)).max(axis=(0,2)))
            # conservative tolerance, retain ties if needed for numerical safety
            mask=bound<=best+1e-12
            for row,st in zip(S[mask],start[mask]):
                choices=np.arange(st,n-q+1);keep.append(np.column_stack((np.tile(row,(len(choices),1)),choices)))
        if not keep:break
        front=np.concatenate(keep)
    return best,incumbent,dict(nodes=nodes,leaves=tested,heuristic_evals=ev)

def instance(seed,n):
    r=np.random.default_rng(seed);G=4;g=np.arange(n)%G;r.shuffle(g);angles=r.uniform(-np.pi,np.pi,G);A=[]
    for i in g:
        a=angles[i]; normal=np.array([np.cos(a),np.sin(a)]);h=np.column_stack([np.tile(normal,(8,1)),r.uniform(-1.5,1.5)+r.normal(0,.12,8)]);A.append(h.T@h/r.uniform(.05,.15)**2)
    I=np.diag(1/r.uniform(.15,.5,3)**2);J=np.column_stack([np.cos(angles[:2]),np.sin(angles[:2]),r.uniform(.5,2,2)])
    return np.array(A),I,J,g

def main():
    rows=[]
    for n,k,num in [(12,5,30),(18,6,20),(24,8,6)]:
        for seed in range(num):
            A,I,J,g=instance(seed+2000,n);vals={}
            for mode in ['union','directional']:
                t=time.perf_counter();b,s,stats=exact_batch(A,I,J,g,k,mode);dt=time.perf_counter()-t;vals[mode]=b;rows.append(dict(n=n,k=k,seed=seed,method=mode,objective=b,seconds=dt,**stats))
            assert np.isclose(vals['union'],vals['directional'],rtol=1e-8,atol=1e-12),vals
            if n<=24:
                t=time.perf_counter();it=itertools.combinations(range(n),k);b=float("inf");total=0
                while True:
                    x=np.array(list(itertools.islice(it,4096)))
                    if len(x)==0:break
                    total+=len(x);b=min(b,objective(x,A,I,J,g).min())
                dt=time.perf_counter()-t;assert np.isclose(b,vals['directional'],rtol=1e-8,atol=1e-12),(b,vals)
                rows.append(dict(n=n,k=k,seed=seed,method='enumeration',objective=b,seconds=dt,nodes=total,leaves=total,heuristic_evals=0))
            print(n,seed,[(x['method'],round(x['seconds'],3),x['nodes']) for x in rows if x['n']==n and x['seed']==seed],flush=True)
    out=Path(__file__).parent/'results'/'search.csv';out.parent.mkdir(exist_ok=True);w=csv.DictWriter(out.open('w',newline=''),fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
