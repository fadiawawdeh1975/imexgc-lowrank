"""Sec. 5.6: single BUC run at eps=1e-6 (1d1v) at dt = 2.4 eps; updates the 1d sweep file."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json
from imexgc import bgk1d as B, buc
from imexgc.core import tableau, to_full
tab=tableau("ARS443"); eps=1e-6; T=0.5
P=B.BGK1D(eps=eps); F0=P.initial(); m0=P.moments_full(F0).sum(0)
tol=1e-6*np.linalg.norm(F0); X,s,Yt=np.linalg.svd(F0,full_matrices=False); r=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
U0=(X[:,:r],np.diag(s[:r]),Yt[:r].T)
Fr=F0.copy()
for i in range(int(round(T/2.5e-4))): Fr=B.step_full(P,Fr,2.5e-4,tab)
nr=np.linalg.norm(Fr); dt=2.4*eps; nb=int(round(T/dt))
U=U0; t=time.time()
for i in range(nb): U=buc.step_buc(P,U,dt,tol)
tb=time.time()-t; Uf=to_full(U)
V=U0; t=time.time()
for i in range(100): V=B.step_lowrank(P,V,0.005,tab,tol,conserve="lomac")
ti=time.time()-t; Vf=to_full(V)
row=dict(T=T,buc_dt=dt,buc_steps=nb,buc_time=tb,buc_extrap=False,buc_err=float(np.linalg.norm(Uf-Fr)/nr),
         buc_drift=float(np.max(np.abs(P.moments_full(Uf).sum(0)-m0)/np.array([m0[0],m0[0],m0[2]]))),buc_rank=U[0].shape[1],
         imex_dt=0.005,imex_steps=100,imex_time=ti,imex_err=float(np.linalg.norm(Vf-Fr)/nr),
         imex_drift=float(np.max(np.abs(P.moments_full(Vf).sum(0)-m0)/np.array([m0[0],m0[0],m0[2]]))),imex_rank=V[0].shape[1])
print(row); d=json.load(open(RES+"buc_sweep_1d_1.0_1e-1_1e-2_1e-3_1e-4_1e-5_1e-6.json")); d["1e-06"]=row
json.dump(d,open(RES+"buc_sweep_1d_1.0_1e-1_1e-2_1e-3_1e-4_1e-5_1e-6.json","w"))
