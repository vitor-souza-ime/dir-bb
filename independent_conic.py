"""Independent mixed-integer rotated-cone formulation using optional SCIP.
No supporting cuts from DIR-BB. SCIP's global nonlinear solver is the backend.
Numerical dual bound, not interval-verified. See docs/FINAL_PROTOCOL.md.
"""
import time
import numpy as np
from search import objective,exact_batch

def factor(A):
    e,V=np.linalg.eigh(A);keep=e>0
    # Do not discard small positive eigenvalues; truncate numerical negative roundoff only.
    if e.min()<-1e-8*max(1.,abs(e).max()):raise ValueError('non-PSD matrix')
    return V[:,keep]*np.sqrt(e[keep])

def witness(A,I,J,g,subset):
    """Construct the exact variational minimum for fixed binary selection."""
    B=[factor(I),*[factor(a) for a in A]];s=set(subset);res=[]
    for f in range(int(max(g))+1):
        active=[0]+[i+1 for i in s if g[i]!=f];M=sum((B[i]@B[i].T for i in active),np.zeros_like(I))
        for j in J:
            v=np.linalg.solve(M,j);u={i:B[i].T@v for i in active};res.append((f,j,u,sum(float(x@x) for x in u.values())))
    return B,res

def solve_conic(A,I,J,g,k,seconds=3.,tol=1e-7):
    from pyscipopt import Model,quicksum
    start=time.perf_counter();best,s,_=exact_batch(A,I,J,g,k,'greedy');best=float(best);scale=best;n=len(A)
    B,ws=witness(A,I,J,g,s)
    # Scale the right hand side so eta is on the order of one.
    model=Model('DIRBB-independent-conic');model.hideOutput();model.setIntParam('parallel/maxnthreads',1)
    model.setRealParam('limits/gap',tol);model.setRealParam('numerics/feastol',1e-9)
    z=[model.addVar(vtype='B',name=f'z_{i}') for i in range(n)];eta=model.addVar(lb=0.,ub=1.+1e-7,name='eta')
    model.addCons(quicksum(z)==k);model.setObjective(eta,'minimize')
    warm=[(eta,1.),*((x,float(i in s)) for i,x in enumerate(z))]
    for ft,(f,j,ws_u,_) in enumerate(ws):
        active=[0]+[i+1 for i in range(n) if g[i]!=f and B[i+1].shape[1]];us=[];ts=[]
        for i in active:
            v=[model.addVar(lb=-1.000001,ub=1.000001,name=f'u_{ft}_{i}_{d}') for d in range(B[i].shape[1])]
            t=model.addVar(lb=0.,ub=1.000001,name=f't_{ft}_{i}');us.append(v);ts.append(t)
            model.addCons(quicksum(x*x for x in v)<=t if i==0 else quicksum(x*x for x in v)<=z[i-1]*t)
            val=ws_u.get(i,np.zeros(len(v)))/np.sqrt(scale);warm.extend((x,float(y)) for x,y in zip(v,val));warm.append((t,float(val@val)))
        for d in range(3):model.addCons(quicksum(float(B[i][d,a])*us[h][a] for h,i in enumerate(active) for a in range(len(us[h])))==float(j[d]/np.sqrt(scale)))
        model.addCons(quicksum(ts)<=eta)
    rem=seconds-(time.perf_counter()-start)
    if rem<=0:return best,s,dict(lower_bound=0.,status='model_build_limit',nodes=0,seconds=time.perf_counter()-start)
    sol=model.createSol()
    for var,val in warm:model.setSolVal(sol,var,val)
    model.addSol(sol,free=True);model.setRealParam('limits/time',max(.001,seconds-(time.perf_counter()-start)))
    model.optimize();sol=model.getBestSol()
    if sol is not None:
        ss=np.array([i for i,x in enumerate(z) if model.getSolVal(sol,x)>.5],int)
        if len(ss)==k:
            val=float(objective(ss[None],A,I,J,g)[0])
            if val<best:best=val;s=ss
    raw=float(model.getDualbound());low=max(0.,raw*scale-1e-9*scale) if np.isfinite(raw) and abs(raw)<1e19 else 0.
    if low>best+1e-7*max(scale,best):raise ArithmeticError('SCIP dual bound contradicts feasible value')
    low=min(best,low);status='certified_tolerance' if (best-low)/best<=tol else str(model.getStatus())
    return best,s,dict(lower_bound=low,status=status,nodes=int(model.getNNodes()),seconds=time.perf_counter()-start)
