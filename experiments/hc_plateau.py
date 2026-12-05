"""Sec. 5.3: error plateau versus truncation tolerance (supporting run). Usage: python hc_plateau.py a|b"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, sys
from imexgc import varcoeff as V
from imexgc.core import tableau, truncate_svals, to_full
n=512; T=2.0; dt=0.05; tab=tableau("ARS222"); P=V.HighContrastAC(n,gamma=2.5); A0=P.initial()
Uf=V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tab); nf=np.linalg.norm(Uf)
Xa,sa,Ya=np.linalg.svd(A0)
variants={"a":[(1e-8,"all",2),(1e-10,"lean",2)],"b":[(1e-8,"lean",3),(1e-8,"lean",1)]}[sys.argv[1]]
for rt,aug,ext in variants:
  tol=rt*nf; r0=truncate_svals(sa,tol); U0=(Xa[:,:r0],np.diag(sa[:r0]),Ya[:r0].T); E0=(Xa[:,:ext*r0],Ya[:ext*r0].T)
  t=time.time(); U=V.integrate(V.step_lowrank_vc,U0,T,dt,lowrank=True,prob=P,tab=tab,tol=tol,ext=ext,E=E0,aug=aug)
  print(rt,aug,ext,"time %.0fs"%(time.time()-t),"rank",U[0].shape[1],"err %.2e"%(np.linalg.norm(to_full(U)-Uf)/nf),flush=True)
