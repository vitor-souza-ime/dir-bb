"""Directional B&B with batched symmetric forms and joint lower bounds.
The lower bound is valid for PSD blocks and a positive definite prior.
"""
import numpy as np
from search import objective

def sym(M):
    return np.stack([M[...,0,0],M[...,1,1],M[...,2,2],M[...,0,1],M[...,0,2],M[...,1,2]],-1)

def quad(v):
    x,y,z=np.moveaxis(v,-1,0)
    return np.stack([x*x,y*y,z*z,2*x*y,2*x*z,2*y*z],-1)

def solve(A,I,J,g,k,mode='joint',chunk=512,seed_set=None):
    n=len(A);F=int(max(g))+1;T=len(J)
    if not 0<k<=n:raise ValueError('invalid k')
    blocks=A[None]* (g[None,:]!=np.arange(F)[:,None])[...,None,None]
    ev=0;s=np.arange(n)
    while len(s)>k:
        opts=np.array([np.delete(s,i) for i in range(len(s))]);vv=objective(opts,A,I,J,g);ev+=len(opts);s=opts[vv.argmin()]
    best=float(objective(s[None],A,I,J,g)[0]);ev+=1
    if seed_set is not None:
        z=np.asarray(seed_set,int)
        if len(z)==k and len(set(z))==k and min(z)>=0 and max(z)<n:
            vv=float(objective(z[None],A,I,J,g)[0]);ev+=1
            if vv<best:s=z.copy();best=vv
    while k<n:
        opts=np.array([np.sort(np.r_[np.delete(s,i),j]) for i in range(k) for j in range(n) if j not in s]);vv=objective(opts,A,I,J,g);ev+=len(opts);i=vv.argmin()
        if vv[i]>=best-1e-13:break
        best=float(vv[i]);s=opts[i]
    if k==n:return best,s,dict(nodes=1,leaves=1,heuristic_evals=ev)
    # Sort by incumbent membership first; tie-breaking uses total information trace.
    order=np.lexsort((-np.trace(A,axis1=1,axis2=2),~np.isin(np.arange(n),s)))
    inverse=np.argsort(order);inc=inverse[s];s=inc.copy();blocks=blocks[:,order]
    suffix=np.concatenate([np.cumsum(blocks[:,::-1],axis=1)[:,::-1],np.zeros((F,1,3,3))],axis=1)
    b6=sym(blocks); idx=np.arange(n);nodes=leaves=0
    front=np.empty((1,0),int)
    # incumbent variational witnesses; each defines an affine lower bound on objective.
    V0=np.einsum('fij,tj->fti',np.linalg.inv(I+blocks[:,s].sum(1)),J)
    C0=quad(V0); G0=np.einsum('ftd,fnd->ftn',C0,b6).reshape(F*T,n)
    N0=(2*np.einsum('ti,fti->ft',J,V0)-np.einsum('ftd,d->ft',C0,sym(I))).ravel()
    # Active cuts and equal mixture: f >= convex combination of affine cuts.
    active=(N0-G0[:,s].sum(1)); weights=np.exp((active-active.max())/max(abs(best)*.10,1e-15));weights/=weights.sum()
    GG=np.vstack([G0,weights@G0]);NN=np.r_[N0,weights@N0]
    for depth in range(k+1):
        keep=[];q=k-depth
        for p in range(0,len(front),chunk):
            S=front[p:p+chunk];B=len(S);start=S[:,-1]+1 if depth else np.zeros(B,int);nodes+=B
            Ip=I+blocks[:,S].sum(axis=-3)
            if q==0:
                vals=np.einsum('ti,fbij,tj->fbt',J,np.linalg.inv(Ip),J).max(axis=(0,2));leaves+=B;a=vals.argmin()
                if vals[a]<best:best=float(vals[a]);s=S[a].copy()
                continue
            R=suffix[:,start]; total=Ip+R
            # inexpensive joint cuts (affine bound, q largest gains among remaining)
            if mode=='joint':
                fixed=GG[:,S].sum(-1) if depth else np.zeros((len(GG),B))
                gains=np.where(idx[None,None,:]>=start[None,:,None],GG[:,None,:],-np.inf)
                ub=np.partition(gains,n-q,axis=-1)[...,-q:].sum(-1)
                cheap=(NN[:,None]-fixed-ub).max(0)
                mask=cheap<=best+1e-12
                S=S[mask];start=start[mask];Ip=Ip[:,mask];R=R[:,mask];total=total[:,mask]
                if not len(S):continue
            bound=np.einsum('ti,fbij,tj->fbt',J,np.linalg.inv(total),J).max(axis=(0,2))
            mask=bound<=best+1e-12;S=S[mask];start=start[mask];Ip=Ip[:,mask];R=R[:,mask];bound=bound[mask]
            if not len(S):continue
            frac=q/(n-start); V=np.einsum('fbij,tj->fbti',np.linalg.inv(Ip+R*frac[None,:,None,None]),J)
            c=quad(V);nom=np.einsum('ti,fbti->fbt',J,V)**2;base=np.einsum('fbtd,fbd->fbt',c,sym(Ip))
            gain=np.einsum('fbtd,fnd->fbtn',c,b6,optimize=True);gain=np.where(idx[None,None,None,:]>=start[None,:,None,None],gain,-np.inf)
            top=np.partition(gain,n-q,axis=-1)[...,-q:].sum(-1)
            bound=np.maximum(bound,(nom/(base+top)).max(axis=(0,2)))
            if mode=='joint':
                # Variational affine bound: choose scaled witness optimal for the relaxed directional denominator.
                dot=np.einsum('ti,fbti->fbt',J,V); scale=dot/(base+top)
                a=2*dot*scale-base*scale**2; G=gain*scale[...,None]**2
                # convex combination of near-worst individual bounds, valid for every extension
                scores=nom/(base+top); w=np.exp((scores-scores.max(axis=(0,2),keepdims=True))/max(abs(best)*.10,1e-15));w/=w.sum(axis=(0,2),keepdims=True)
                # avoid 0 * -inf outside remaining indices
                G=np.where(idx[None,None,None,:]>=start[None,:,None,None],G,0.)
                joint_gain=np.einsum('fbt,fbtn->bn',w,G);joint_gain=np.where(idx[None,:]>=start[:,None],joint_gain,-np.inf)
                jt=(w*a).sum(axis=(0,2))-np.partition(joint_gain,n-q,axis=-1)[...,-q:].sum(-1)
                bound=np.maximum(bound,jt)
            mask=bound<=best+1e-12
            for row,st in zip(S[mask],start[mask]):
                choices=np.arange(st,n-q+1);keep.append(np.column_stack((np.tile(row,(len(choices),1)),choices)))
        if not keep:break
        front=np.concatenate(keep)
    return best,np.sort(order[s]),dict(nodes=nodes,leaves=leaves,heuristic_evals=ev)
