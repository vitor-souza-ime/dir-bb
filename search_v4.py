"""Time-bounded directional B&B, with root LP-derived joint cut certificates.
3D planar pose information matrices; numeric bounds, not interval arithmetic.
"""
import time, heapq, itertools
import numpy as np
from scipy.optimize import linprog
from search import objective, exact_batch
from search_v3 import sym, quad


def affine_cuts(blocks,I,J,x):
    M=I+np.einsum('fnij,n->fij',blocks,x)
    V=np.einsum('fij,tj->fti',np.linalg.inv(M),J)
    G=np.einsum('fti,fnij,ftj->ftn',V,blocks,V).reshape(-1,len(x))
    C=(2*np.einsum('ti,fti->ft',J,V)-np.einsum('fti,ij,ftj->ft',V,I,V)).ravel()
    return C,G


def root_cuts(blocks,I,J,k,s,deadline,rounds=12):
    """LP epigraph outer approximation. Dual weights are projected to simplex;
    the resulting joint cut is valid independently of solver tolerances."""
    n=blocks.shape[1]; x=np.full(n,k/n); c,g=affine_cuts(blocks,I,J,x)
    c1,g1=affine_cuts(blocks,I,J,np.isin(np.arange(n),s).astype(float))
    C=np.r_[c,c1];G=np.vstack([g,g1]); mixes=[];steps=0
    scale=max(np.max(c1-g1[:,s].sum(1)),1e-15)
    for i in range(rounds):
        rem=deadline-time.perf_counter()
        if rem<=0:break
        res=linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[-G/scale,-np.ones(len(G))],b_ub=-C/scale,
                    A_eq=np.r_[np.ones(n),0][None],b_eq=[k],bounds=[(0,1)]*n+[(0,None)],
                    method='highs',options={'time_limit':max(.001,rem)})
        steps+=1
        if not res.success:break
        w=np.maximum(0,-np.asarray(res.ineqlin.marginals)); sw=w.sum()
        if sw>0:
            w/=sw;mixes.append((float(w@C),w@G))
        x=np.clip(res.x[:n],0,1); c,g=affine_cuts(blocks,I,J,x)
        if max(c-g@x)<=res.x[-1]*scale+1e-8*scale:break
        C=np.r_[C,c];G=np.vstack([G,g])
    return mixes,steps


def solve_anytime(A,I,J,g,k,seconds=10.,mode='v4',chunk=128,rtol=1e-7, max_frontier=200000,seed_set=None):
    """Both modes share engine, initialization, timing and stopping criteria.
    v3_bounds: individual + joint v3 cuts; v4: adds LP-derived global cuts.
    Returns feasible upper bound and global numerical lower bound, even on timeout.
    """
    if mode not in ('v3_bounds','v4'):raise ValueError(mode)
    n=len(A); F=int(max(g))+1; T=len(J)
    if not 0<k<=n or seconds<=0:raise ValueError('invalid k/time')
    t0=time.perf_counter();deadline=t0+seconds
    # Valid immediate incumbent; local greedy initialization counted in runtime.
    s=np.arange(k);best=float(objective(s[None],A,I,J,g)[0]);ev=1
    if seed_set is not None:
        z=np.asarray(seed_set,int)
        if len(z)==k and len(set(z))==k and min(z)>=0 and max(z)<n:
            v=float(objective(z[None],A,I,J,g)[0]);ev+=1
            if v<best:best=v;s=z.copy()
    # time-aware backward greedy and one-swap; avoid unbounded startup
    z=np.arange(n)
    while len(z)>k and time.perf_counter()<deadline:
        opts=np.array([np.delete(z,i) for i in range(len(z))]);vv=objective(opts,A,I,J,g);ev+=len(opts);z=opts[vv.argmin()]
    if len(z)==k:
        v=float(objective(z[None],A,I,J,g)[0]);ev+=1
        if v<best:best=v;s=z.copy()
    while k<n and time.perf_counter()<deadline:
        opts=np.array([np.sort(np.r_[np.delete(s,i),j]) for i in range(k) for j in range(n) if j not in s]);vv=objective(opts,A,I,J,g);ev+=len(opts);i=vv.argmin()
        if vv[i]>=best-1e-13:break
        best=float(vv[i]);s=opts[i]
    blocks=A[None]*(g[None,:]!=np.arange(F)[:,None])[...,None,None]
    if k==n:return best,s,dict(lower_bound=best,relative_gap=0.,status='certified_tolerance',nodes=1,leaves=1,heuristic_evals=ev,lp_iterations=0,seconds=time.perf_counter()-t0,peak_frontier=0)
    # Incumbent variational cuts and one softmax joint cut (v0.3).
    C,G=affine_cuts(blocks,I,J,np.isin(np.arange(n),s).astype(float));act=C-G[:,s].sum(1);w=np.exp((act-act.max())/max(abs(best)*.1,1e-15));w/=w.sum();C=np.r_[C,w@C];G=np.vstack([G,w@G]);lpsteps=0
    if mode=='v4' and time.perf_counter()<deadline:
        mixes,lpsteps=root_cuts(blocks,I,J,k,s,min(deadline,t0+seconds*.2))
        if mixes:C=np.r_[C,[c for c,gain in mixes]];G=np.vstack([G,*[gain for c,gain in mixes]])
    order=np.lexsort((-np.trace(A,axis1=1,axis2=2),~np.isin(np.arange(n),s)));inv=np.argsort(order);s=inv[s];blocks=blocks[:,order];G=G[:,order]
    suffix=np.concatenate([np.cumsum(blocks[:,::-1],axis=1)[:,::-1],np.zeros((F,1,3,3))],axis=1);b6=sym(blocks);idx=np.arange(n)
    # Heap of batches, each containing prefix nodes with a common conservative inherited bound.
    # For discarded nodes L >= U-tolerance; remember the smallest discarded lower bound.
    seq=itertools.count();heap=[(0.,next(seq),np.empty((1,0),int))];pending=1;peak=1;nodes=leaves=0;discarded=float('inf');status='time_limit'
    numerical_pad=max(1e-13,1e-10*abs(best))
    while heap and time.perf_counter()<deadline:
        inherited,_,S=heapq.heappop(heap);pending-=len(S);B=len(S);depth=S.shape[1];q=k-depth
        threshold=best*(1-rtol)
        if inherited>=threshold:discarded=min(discarded,inherited);continue
        nodes+=B;start=S[:,-1]+1 if depth else np.zeros(B,int);Ip=I+blocks[:,S].sum(axis=-3)
        if q==0:
            vals=np.einsum('ti,fbij,tj->fbt',J,np.linalg.inv(Ip),J).max(axis=(0,2));leaves+=B;i=vals.argmin()
            if vals[i]<best:best=float(vals[i]);s=S[i].copy()
            continue
        fixed=G[:,S].sum(-1) if depth else np.zeros((len(G),B));gain=np.where(idx[None,None,:]>=start[None,:,None],G[:,None,:],-np.inf);ub=np.partition(gain,n-q,axis=-1)[...,-q:].sum(-1)
        lb=np.maximum(inherited,(C[:,None]-fixed-ub).max(0)-numerical_pad)
        def prune(lb,S,start,Ip):
            nonlocal discarded
            mask=lb<best*(1-rtol)
            if np.any(~mask):discarded=min(discarded,float(lb[~mask].min()))
            return lb[mask],S[mask],start[mask],Ip[:,mask]
        lb,S,start,Ip=prune(lb,S,start,Ip)
        if not len(S):continue
        R=suffix[:,start];total=Ip+R;lb=np.maximum(lb,np.einsum('ti,fbij,tj->fbt',J,np.linalg.inv(total),J).max(axis=(0,2))-numerical_pad)
        lb,S,start,Ip=prune(lb,S,start,Ip)
        if not len(S):continue
        R=suffix[:,start];frac=q/(n-start);V=np.einsum('fbij,tj->fbti',np.linalg.inv(Ip+R*frac[None,:,None,None]),J);c=quad(V);dot=np.einsum('ti,fbti->fbt',J,V);base=np.einsum('fbtd,fbd->fbt',c,sym(Ip));gain=np.einsum('fbtd,fnd->fbtn',c,b6,optimize=True);mask=idx[None,None,None,:]>=start[None,:,None,None];gain=np.where(mask,gain,-np.inf);top=np.partition(gain,n-q,axis=-1)[...,-q:].sum(-1);scores=dot**2/(base+top);lb=np.maximum(lb,scores.max(axis=(0,2))-numerical_pad)
        sc=dot/(base+top);a=2*dot*sc-base*sc**2;GG=np.where(mask,gain,0.)*sc[...,None]**2;w=np.exp((scores-scores.max(axis=(0,2),keepdims=True))/max(abs(best)*.1,1e-15));w/=w.sum(axis=(0,2),keepdims=True);jg=np.einsum('fbt,fbtn->bn',w,GG);jg=np.where(idx[None,:]>=start[:,None],jg,-np.inf);lb=np.maximum(lb,(w*a).sum(axis=(0,2))-np.partition(jg,n-q,axis=-1)[...,-q:].sum(-1)-numerical_pad)
        lb,S,start,Ip=prune(lb,S,start,Ip)
        if not len(S):continue
        # Memory bound: retain current nodes as unresolved if expansion would exceed cap.
        sizes=n-q+1-start
        if pending+sizes.sum()>max_frontier:
            heapq.heappush(heap,(float(lb.min()),next(seq),S));pending+=len(S);status='frontier_limit';break
        # Batch adjacent nodes by bound; all children inherit parent's bound.
        ix=np.argsort(lb);kids=[];bounds=[]
        for row,st,l in zip(S[ix],start[ix],lb[ix]):
            choices=np.arange(st,n-q+1);kids.append(np.column_stack((np.tile(row,(len(choices),1)),choices)));bounds.extend([float(l)]*len(choices))
        kids=np.concatenate(kids);bounds=np.asarray(bounds)
        for a0 in range(0,len(kids),chunk):
            sub=kids[a0:a0+chunk];heapq.heappush(heap,(float(bounds[a0:a0+chunk].min()),next(seq),sub));pending+=len(sub)
        peak=max(peak,pending)
    low=min(best,discarded,heap[0][0] if heap else float('inf'));low=max(0.,low);gap=(best-low)/max(best,1e-15)
    if gap<=rtol+1e-12:status='certified_tolerance'
    elif not heap:raise ArithmeticError('unresolved gap without frontier')
    return best,np.sort(order[s]),dict(lower_bound=low,relative_gap=gap,status=status,nodes=nodes,leaves=leaves,heuristic_evals=ev,lp_iterations=lpsteps,seconds=time.perf_counter()-t0,peak_frontier=peak)
