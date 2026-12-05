"""Sec. 5.3: full versus lean basis augmentation (supporting run)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time
from imexgc import varcoeff as V
from imexgc.core import tableau, truncate_svals, to_full
n=256; T=2.0; dt=0.05; P=V.HighContrastAC(n,gamma=2.5); A0=P.initial(); tab=tableau("ARS222")
t=time.time(); Uf=V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tab); print("full %.1fs"%(time.time()-t)); nf=np.linalg.norm(Uf)
Xa,sa,Ya=np.linalg.svd(A0)
for rt in [1e-8,1e-6]:
  for aug in ["all","lean"]:
    tol=rt*nf; r0=truncate_svals(sa,tol); U0=(Xa[:,:r0],np.diag(sa[:r0]),Ya[:r0].T); E0=(Xa[:,:2*r0],Ya[:2*r0].T)
    t=time.time(); U=V.integrate(V.step_lowrank_vc,U0,T,dt,lowrank=True,prob=P,tab=tab,tol=tol,ext=2,E=E0,aug=aug)
    print(rt,aug,"time %.1fs"%(time.time()-t),"rank",U[0].shape[1],"err vs full %.2e"%(np.linalg.norm(to_full(U)-Uf)/nf),flush=True)
