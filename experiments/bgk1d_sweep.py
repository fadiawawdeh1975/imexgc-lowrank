"""Sec. 5.4, Table 4: BGK 1d1v accuracy and moment drift across epsilon."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json
from imexgc import bgk1d as B
from imexgc.core import tableau, to_full, compress
tab=tableau("ARS443"); T=1.0; dt=0.005; n=int(round(T/dt)); out={}
def tot(P,F): return P.moments_full(F).sum(0)
for eps in [1.0,1e-1,1e-2,1e-3,1e-4,1e-6]:
  P=B.BGK1D(eps=eps); F0=P.initial(); m0=tot(P,F0); row={}
  t=time.time(); F=F0.copy()
  for i in range(n): F=B.step_full(P,F,dt,tab)
  row["full_time"]=time.time()-t; row["full_drift"]=float(np.max(np.abs(tot(P,F)-m0)/np.abs(m0).clip(1e-3)))
  Fe=F0.copy(); ok=True
  with np.errstate(all="ignore"):
    for i in range(n):
      Fe=B.step_full(P,Fe,dt,tab,explicit=True)
      if not np.all(np.isfinite(Fe)) or np.abs(Fe).max()>1e3: ok=False; break
  row["explicit_stable"]=ok
  nF=np.linalg.norm(F); rhoF=P.moments_full(F)[:,0]
  tol=1e-6*np.linalg.norm(F0)
  for name,kw in [("lomac",dict(interp="W",conserve="lomac")),("W",dict(interp="W")),("W_nocons",dict(interp="W",conserve=False)),("plain",dict(interp="plain",conserve="lomac")),("orth",dict(interp="orth",conserve="lomac"))]:
    U=compress([(F0,np.eye(P.nv),np.eye(P.nv))],tol); B.STATS["rank"].clear(); P.nevals=0; t=time.time()
    for i in range(n): U=B.step_lowrank(P,U,dt,tab,tol,**kw)
    Uf=to_full(U)
    row[name]={"err":float(np.linalg.norm(Uf-F)/nF),"err_rho":float(np.linalg.norm(P.moments_full(Uf)[:,0]-rhoF)/np.linalg.norm(rhoF)),
               "drift":float(np.max(np.abs(tot(P,Uf)-m0)/np.abs(m0).clip(1e-3))),"rmax":max(B.STATS["rank"]),"rend":U[0].shape[1],
               "time":time.time()-t,"nevals":P.nevals}
  out[str(eps)]=row
  print(f"eps={eps:g}: explicit stable={ok}, full drift {row['full_drift']:.1e}")
  for name in ["lomac","W","W_nocons","plain","orth"]:
    r=row[name]; print(f"   {name:9s} err {r['err']:.2e} rho {r['err_rho']:.2e} drift {r['drift']:.1e} rank {r['rend']}/{r['rmax']} M-evals {r['nevals']:.1e} {r['time']:.1f}s",flush=True)
json.dump(out,open(RES+"bgk_sweep.json","w"))
