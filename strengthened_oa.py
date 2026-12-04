"""LP-warmed MILP outer approximation, independent comparator, not a published reproduction."""
import time
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from search import objective,exact_batch

def solve_strong_oa(A,I,J,g,k,seconds=3.,tol=1e-7):
 t0=time.perf_counter();end=t0+seconds;n=len(A);B=A[None]*(g[None,:]!=np.arange(int(max(g))+1)[:,None])[...,None,None]
 best,s,_=exact_batch(A,I,J,g,k,'greedy');best=float(best);scale=max(best,1e-15);low=0.;rows=[];rhs=[];seen=set();it=0;lp=0
 def cuts(x):
  M=I+np.einsum('fnij,n->fij',B,x);V=np.einsum('fij,tj->fti',np.linalg.inv(M),J)
  G=np.einsum('fti,fnij,ftj->ftn',V,B,V).reshape(-1,n);C=(2*np.einsum('ti,fti->ft',J,V)-np.einsum('fti,ij,ftj->ft',V,I,V)).ravel()
  rows.extend(np.c_[-G/scale,-np.ones(len(G))]);rhs.extend(-C/scale);return float(max(C-G@x)/scale)
 c=np.r_[np.zeros(n),1.];eq=np.r_[np.ones(n),0.][None]
 cuts(np.full(n,k/n));cuts(np.isin(np.arange(n),s).astype(float))
 for _ in range(12):
  rem=min(end,t0+seconds*.2)-time.perf_counter()
  if rem<=0:break
  r=linprog(c,A_ub=rows,b_ub=rhs,A_eq=eq,b_eq=[k],bounds=[(0,1)]*n+[(0,None)],method='highs',options={'time_limit':max(.001,rem)});lp+=1
  if not r.success:break
  w=np.maximum(0,-r.ineqlin.marginals)
  if w.sum()>0:
   w/=w.sum();G=-w@np.asarray(rows)[:,:n];C=-w@np.asarray(rhs);low=max(low,(C-np.partition(G,n-k)[-k:].sum())*scale-1e-10*scale)
  if cuts(np.clip(r.x[:n],0,1))<=r.x[-1]+1e-8:break
 status='time_limit'
 while time.perf_counter()<end:
  r=milp(c,integrality=np.r_[np.ones(n),0],bounds=Bounds(np.zeros(n+1),np.r_[np.ones(n),np.inf]),constraints=LinearConstraint(np.vstack([eq,rows]),np.r_[k,np.full(len(rows),-np.inf)],np.r_[k,rhs]),options={'time_limit':max(.001,end-time.perf_counter()),'mip_rel_gap':1e-9});it+=1
  d=getattr(r,'mip_dual_bound',None)
  if d is not None and np.isfinite(d):low=max(low,float(d)*scale-1e-10*scale)
  if r.x is None:break
  z=np.flatnonzero(r.x[:n]>.5)
  if len(z)!=k:break
  v=float(objective(z[None],A,I,J,g)[0])
  if v<best:best=v;s=z
  if low>best+tol*best:raise ArithmeticError('invalid certificate')
  if best-low<=tol*best:break
  if tuple(z) in seen:status='stalled';break
  seen.add(tuple(z));cuts(np.isin(np.arange(n),z).astype(float))
 if low>best+tol*best:raise ArithmeticError('invalid certificate')
 low=min(best,max(0.,low));gap=(best-low)/best
 if gap<=tol:status='certified_tolerance'
 return best,s,dict(lower_bound=low,relative_gap=gap,status=status,iterations=it,lp_iterations=lp,seconds=time.perf_counter()-t0)
