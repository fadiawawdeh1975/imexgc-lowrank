"""Sec. 5.4, Table 5: BGK 1d1v temporal convergence."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, json
from imexgc import bgk1d as B
from imexgc.core import tableau, to_full, compress
tab=tableau("ARS443"); T=0.5; dts=[0.005,0.0025,0.00125,0.000625]; out={"dts":dts}
for eps in [1.0,1e-2,1e-6]:
  P=B.BGK1D(eps=eps); F0=P.initial()
  Fr=F0.copy(); dtr=1.5625e-4
  for i in range(int(round(T/dtr))): Fr=B.step_full(P,Fr,dtr,tab)
  nr=np.linalg.norm(Fr); ef=[]; el=[]; rk=[]
  for dt in dts:
    n=int(round(T/dt)); F=F0.copy()
    for i in range(n): F=B.step_full(P,F,dt,tab)
    ef.append(float(np.linalg.norm(F-Fr)/nr))
    tol=1e-9*np.linalg.norm(F0); U=compress([(F0,np.eye(P.nv),np.eye(P.nv))],tol)
    for i in range(n): U=B.step_lowrank(P,U,dt,tab,tol,conserve="lomac")
    el.append(float(np.linalg.norm(to_full(U)-Fr)/nr)); rk.append(U[0].shape[1])
  out[str(eps)]={"full":ef,"lowrank":el,"rank":rk}
  q=lambda e: " ".join(f"{np.log2(e[i]/e[i+1]):.2f}" for i in range(len(e)-1))
  print(f"eps={eps:g}\n  full    "+" ".join(f"{e:.2e}" for e in ef)+"  rates "+q(ef)+"\n  lowrank "+" ".join(f"{e:.2e}" for e in el)+"  rates "+q(el)+f"  ranks {rk}",flush=True)
json.dump(out,open(RES+"bgk_order.json","w"))
