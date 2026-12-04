"""Independent MILP outer approximation for the same minimax objective.
Generic supporting-hyperplane comparator using SciPy/HiGHS, not a reproduction of a paper.
Numerical certificate, relative gap on the normalized problem. Time-limited runs remain unresolved.
"""
import time
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from search import objective,exact_batch

def solve_oa(A,I,J,g,k,seconds=2.,tol=1e-7):
 n=len(A);F=int(max(g))+1;blocks=A[None]*(g[None,:]!=np.arange(F)[:,None])[...,None,None]
 start=time.perf_counter();best,s,_=exact_batch(A,I,J,g,k,'greedy');best=float(best);scale=max(best,1e-15);low=0.;rows=[];rhs=[];seen=set();it=0;status='time_limit'
 def cuts(x):
  M=I+np.einsum('fnij,n->fij',blocks,x);V=np.einsum('fij,tj->fti',np.linalg.inv(M),J);G=np.einsum('fti,fnij,ftj->ftn',V,blocks,V).reshape(-1,n);N=(2*np.einsum('ti,fti->ft',J,V)-np.einsum('fti,ij,ftj->ft',V,I,V)).ravel();rows.extend(np.c_[-G/scale,-np.ones(len(G))]);rhs.extend(-N/scale)
 cuts(np.full(n,k/n));cuts(np.isin(np.arange(n),s).astype(float))
 while time.perf_counter()-start<seconds:
  rem=seconds-(time.perf_counter()-start)
  res=milp(np.r_[np.zeros(n),1.],integrality=np.r_[np.ones(n),0],bounds=Bounds(np.zeros(n+1),np.r_[np.ones(n),np.inf]),constraints=LinearConstraint(np.vstack([np.r_[np.ones(n),0],rows]),np.r_[k,np.full(len(rows),-np.inf)],np.r_[k,rhs]),options={'time_limit':max(.01,rem),'mip_rel_gap':1e-9});it+=1
  dual=getattr(res,'mip_dual_bound',None)
  if dual is not None and np.isfinite(dual):low=max(low,float(dual)*scale)
  if res.x is None:break
  x=(res.x[:n]>.5).astype(float);ss=np.flatnonzero(x)
  if len(ss)!=k:break
  val=float(objective(ss[None],A,I,J,g)[0]);
  if val<best:best=val;s=ss
  if low>best+tol*scale:raise ArithmeticError('MILP dual bound exceeds feasible objective')
  if best-low<=tol*scale:status='certified_tolerance';break
  key=tuple(ss)
  if key in seen:status='stalled';break
  seen.add(key);cuts(x)
 return best,s,dict(lower_bound=min(low,best),relative_gap=max(0.,best-low)/max(best,1e-15),status=status,iterations=it,seconds=time.perf_counter()-start)
