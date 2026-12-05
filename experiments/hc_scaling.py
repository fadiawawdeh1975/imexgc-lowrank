"""Sec. 5.3, Table 3: cost versus n for the high-contrast problem. Usage: python hc_scaling.py <n> [full_rank_steps]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json, sys
from imexgc import varcoeff as V
from imexgc.core import tableau, truncate_svals, to_full
gamma=2.5; T=2.0; dt=0.05; tab=tableau("ARS222"); n=int(sys.argv[1]); full_steps=int(sys.argv[2]) if len(sys.argv)>2 else 0
P=V.HighContrastAC(n,gamma=gamma); Pst=V.HighContrastAC(n,gamma=gamma,c0=np.cosh(gamma)); A0=P.initial()
row={"n":n}
nsteps=int(round(T/dt))
if full_steps==0:
  V.pcg.iters.clear(); t=time.time(); Uf=V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tab); row["full"]=time.time()-t; row["full_extrap"]=False
  row["full_pcg"]=float(np.mean(V.pcg.iters)); nf=np.linalg.norm(Uf)
else:
  t=time.time(); V.integrate(V.step_full_vc,A0,full_steps*dt,dt,prob=P,tab=tab); row["full"]=(time.time()-t)*nsteps/full_steps; row["full_extrap"]=True; Uf=None
print(n,"full",row,flush=True)
t=time.time(); Ue=V.integrate(V.step_etd,A0,T,dt,prob=Pst,order=2); row["etd2_time"]=time.time()-t
Xa,sa,Ya=np.linalg.svd(A0); nA=np.linalg.norm(A0)
nref=np.linalg.norm(Uf) if Uf is not None else np.linalg.norm(Ue)
tol=1e-8*nref; r0=truncate_svals(sa,tol); U0=(Xa[:,:r0],np.diag(sa[:r0]),Ya[:r0].T); E0=(Xa[:,:2*r0],Ya[:2*r0].T)
V.pcg.iters.clear(); t=time.time()
U=V.integrate(V.step_lowrank_vc,U0,T,dt,lowrank=True,prob=P,tab=tab,tol=tol,ext=2,E=E0,aug="lean")
row["lr"]=time.time()-t; row["lr_rank"]=U[0].shape[1]; row["lr_pcg"]=float(np.mean(V.pcg.iters))
if Uf is not None:
  row["lr_err"]=float(np.linalg.norm(to_full(U)-Uf)/nf); row["etd2_err_vs_imexfull"]=float(np.linalg.norm(Ue-Uf)/nf)
print(n,row,flush=True)
json.dump(row,open(RES+f"hc_scaling_{n}.json","w"))
