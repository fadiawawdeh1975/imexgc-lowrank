"""Sec. 5.5, Table 8: BGK 2d2v convergence (ill-prepared data)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, json, time
from imexgc import bgk1d as B
from imexgc.bgk2d import BGK2D
from imexgc.core import tableau, to_full
tab=tableau("ARS443"); T=0.24; dts=[0.008,0.004,0.002,0.001]; out={"dts":dts}
for eps in [1.0,1e-2,1e-6]:
  P=BGK2D(nx=24,nv=24,eps=eps); F0=P.initial()
  t=time.time(); Fr=F0.copy(); dtr=2.5e-4
  for i in range(int(round(T/dtr))): Fr=B.step_full(P,Fr,dtr,tab)
  nr=np.linalg.norm(Fr); ef=[]; el=[]; rk=[]
  tol=1e-9*np.linalg.norm(F0); X,s,Yt=np.linalg.svd(F0); r0=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
  for dt in dts:
    n=int(round(T/dt)); F=F0.copy()
    for i in range(n): F=B.step_full(P,F,dt,tab)
    ef.append(float(np.linalg.norm(F-Fr)/nr))
    U=(X[:,:r0],np.diag(s[:r0]),Yt[:r0].T)
    for i in range(n): U=B.step_lowrank(P,U,dt,tab,tol,conserve="lomac")
    el.append(float(np.linalg.norm(to_full(U)-Fr)/nr)); rk.append(U[0].shape[1])
  out[str(eps)]={"full":ef,"lowrank":el,"rank":rk}
  q=lambda e: " ".join(f"{np.log2(e[i]/e[i+1]):.2f}" for i in range(len(e)-1))
  print(f"eps={eps:g} ({time.time()-t:.0f}s)\n  full    "+" ".join(f"{e:.2e}" for e in ef)+"  rates "+q(ef)+"\n  lowrank "+" ".join(f"{e:.2e}" for e in el)+"  rates "+q(el)+f"  ranks {rk}",flush=True)
  json.dump(out,open(RES+"bgk2d_order.json","w"))
