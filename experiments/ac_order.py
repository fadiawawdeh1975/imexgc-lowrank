"""Sec. 5.1, Table 2: temporal convergence orders for IMEX1, ARS(2,2,2), ARS(4,4,3)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json
from imexgc.core import *
from imexgc.allen_cahn import AllenCahn, step_full_fast
n=256; T=2.0
P=AllenCahn(n); A0=P.initial()
Uref=integrate(step_full_fast,A0,T,1e-3,prob=P,tab=tableau("ARS443"))
nr=np.linalg.norm(Uref)
Xa,sa,Ya=np.linalg.svd(A0)
dts=[0.2,0.1,0.05,0.025,0.0125]
res={}
for name in ["IMEX1","ARS222","ARS443"]:
  tab=tableau(name)
  for meth in ["full","deim1","deim2","orth"]:
    errs=[];ranks=[]
    for dt in dts:
      if meth=="full":
        U=integrate(step_full_fast,A0,T,dt,prob=P,tab=tab); e=np.linalg.norm(U-Uref)/nr; rk=0
      else:
        ext=2 if meth=="deim2" else 1; proj="orth" if meth=="orth" else "deim"
        tol=1e-8*nr
        r0=truncate_svals(sa,tol); U0=(Xa[:,:r0],np.diag(sa[:r0]),Ya[:r0].T); E0=(Xa[:,:ext*r0],Ya[:ext*r0].T)
        U=integrate(step_lowrank,U0,T,dt,prob=P,tab=tab,tol=tol,proj=proj,ext=ext,E=E0)
        e=np.linalg.norm(to_full(U)-Uref)/nr; rk=U[0].shape[1]
      errs.append(e); ranks.append(rk)
    rates=np.log2(np.array(errs[:-1])/np.array(errs[1:]))
    res[f"{name}/{meth}"]={"err":errs,"rank":ranks}
    print(f"{name:7s} {meth:6s}", " ".join(f"{e:.2e}" for e in errs), "| rates", " ".join(f"{q:.2f}" for q in rates), "| final ranks",ranks,flush=True)
json.dump({"dts":dts,"res":res},open(RES+"order.json","w"))
