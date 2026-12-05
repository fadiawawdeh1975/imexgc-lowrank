"""Sec. 5.5, Table 6: BGK 2d2v accuracy across epsilon. Usage: python bgk2d_sweep.py 1.0 1e-2 ; python bgk2d_sweep.py 1e-4 1e-6"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json, sys
from imexgc import bgk1d as B
from imexgc.bgk2d import BGK2D
from imexgc.core import tableau, to_full
tab=tableau("ARS443"); T=0.5; dt=0.008; n=int(round(T/dt))
epss=[float(e) for e in sys.argv[1:]]; out={}
def drift(P,F,m0,scale): return float(np.max(np.abs(P.moments_full(F).sum(0)-m0)/scale))
for eps in epss:
  P=BGK2D(eps=eps); F0=P.initial(); m0=P.moments_full(F0).sum(0); scale=np.array([m0[0]]*3+[m0[3]]); row={}
  P.nevals=0; t=time.time(); F=F0.copy()
  for i in range(n): F=B.step_full(P,F,dt,tab)
  row["full"]={"time":time.time()-t,"nevals":P.nevals,"drift":drift(P,F,m0,scale)}
  Fe=F0.copy(); ok=True
  with np.errstate(all="ignore"):
    for i in range(n):
      Fe=B.step_full(P,Fe,dt,tab,explicit=True)
      if not np.all(np.isfinite(Fe)) or np.abs(Fe).max()>1e3: ok=False; break
  row["explicit_stable"]=ok
  nF=np.linalg.norm(F); rhoF=P.moments_full(F)[:,0]
  tol=1e-6*np.linalg.norm(F0); X,s,Yt=np.linalg.svd(F0); r0=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
  for name,kw in [("lomac",dict(interp="W",conserve="lomac")),("nocons",dict(interp="W",conserve=False)),
                  ("plain",dict(interp="plain",conserve="lomac")),("orth",dict(interp="orth",conserve="lomac"))]:
    U=(X[:,:r0],np.diag(s[:r0]),Yt[:r0].T); B.STATS["rank"].clear(); P.nevals=0; t=time.time()
    for i in range(n): U=B.step_lowrank(P,U,dt,tab,tol,**kw)
    Uf=to_full(U)
    row[name]={"err":float(np.linalg.norm(Uf-F)/nF),"err_rho":float(np.linalg.norm(P.moments_full(Uf)[:,0]-rhoF)/np.linalg.norm(rhoF)),
               "drift":drift(P,Uf,m0,scale),"rmax":max(B.STATS["rank"]),"rend":U[0].shape[1],"time":time.time()-t,"nevals":P.nevals}
  out[str(eps)]=row
  print(f"eps={eps:g}: explicit stable={ok}; full {row['full']['time']:.0f}s M-evals {row['full']['nevals']:.1e} drift {row['full']['drift']:.1e}",flush=True)
  for name in ["lomac","nocons","plain","orth"]:
    q=row[name]; print(f"   {name:7s} err {q['err']:.2e} rho {q['err_rho']:.2e} drift {q['drift']:.1e} rank {q['rend']}/{q['rmax']} M-evals {q['nevals']:.1e} {q['time']:.0f}s",flush=True)
json.dump(out,open(RES+f"bgk2d_sweep_{'_'.join(sys.argv[1:])}.json","w"))
