"""Sec. 5.5, Table 8: additional convergence cases. Usage: python bgk2d_order_cases.py wp|wp_c|tight|tight_c|ip_c"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, json, time, sys
from imexgc import bgk1d as B
from imexgc.bgk2d import BGK2D
from imexgc.core import tableau, to_full
tab=tableau("ARS443"); T=0.24; dts=[0.008,0.004,0.002,0.001]
case=sys.argv[1]
eps,rt,wellprep={"wp":(1e-6,1e-9,True),"tight":(1.0,1e-11,False),"ip":(1e-6,1e-9,False),"eps2":(1e-2,1e-9,False)}[case.replace("_c","")]
cm=case.endswith("_c")
P=BGK2D(nx=24,nv=24,eps=eps,cons_M=cm); F0=P.initial()
if wellprep: F0=P.maxwellian(P.moments_full(F0))
Fr=F0.copy(); dtr=2.5e-4
for i in range(int(round(T/dtr))): Fr=B.step_full(P,Fr,dtr,tab)
nr=np.linalg.norm(Fr); ef=[]; el=[]; rk=[]
tol=rt*np.linalg.norm(F0); X,s,Yt=np.linalg.svd(F0); r0=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
for dt in dts:
  n=int(round(T/dt)); F=F0.copy()
  for i in range(n): F=B.step_full(P,F,dt,tab)
  ef.append(float(np.linalg.norm(F-Fr)/nr))
  U=(X[:,:r0],np.diag(s[:r0]),Yt[:r0].T)
  for i in range(n): U=B.step_lowrank(P,U,dt,tab,tol,conserve="lomac")
  el.append(float(np.linalg.norm(to_full(U)-Fr)/nr)); rk.append(U[0].shape[1])
q=lambda e: " ".join(f"{np.log2(e[i]/e[i+1]):.2f}" for i in range(len(e)-1))
print(f"{case} eps={eps:g} tol={rt:g}\n  full    "+" ".join(f"{e:.2e}" for e in ef)+"  rates "+q(ef)+"\n  lowrank "+" ".join(f"{e:.2e}" for e in el)+"  rates "+q(el)+f"  ranks {rk}",flush=True)
json.dump({"dts":dts,"full":ef,"lowrank":el,"rank":rk},open(RES+f"bgk2d_order_{case}.json","w"))
