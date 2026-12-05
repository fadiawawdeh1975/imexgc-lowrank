"""Sec. 5.5, Table 7: BGK 2d2v cost per step versus resolution."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json, sys
from imexgc import bgk1d as B
from imexgc.bgk2d import BGK2D
from imexgc.core import tableau, to_full
tab=tableau("ARS443"); eps=1e-6; nsteps=10; out=[]
for nx,nv in [(16,16),(24,24),(32,32),(48,48),(64,64)]:
  P=BGK2D(nx=nx,nv=nv,eps=eps); dt=0.008*32/nx; F0=P.initial()
  F=F0.copy(); t=time.time()
  for i in range(nsteps): F=B.step_full(P,F,dt,tab)
  tf=(time.time()-t)/nsteps
  tol=1e-6*np.linalg.norm(F0); X,s,Yt=np.linalg.svd(F0,full_matrices=False); r0=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
  row={"nx":nx,"nv":nv,"N":F0.size,"full":tf}
  for name,kw in [("lomac",dict(interp="W",conserve="lomac")),("orth",dict(interp="orth",conserve="lomac"))]:
    U=(X[:,:r0],np.diag(s[:r0]),Yt[:r0].T); P.nevals=0; t=time.time()
    for i in range(nsteps): U=B.step_lowrank(P,U,dt,tab,tol,**kw)
    row[name]=(time.time()-t)/nsteps; row[name+"_err"]=float(np.linalg.norm(to_full(U)-F)/np.linalg.norm(F)); row[name+"_rank"]=U[0].shape[1]
  out.append(row); print(row,flush=True)
  del F, F0, X, Yt
json.dump(out,open(RES+"bgk2d_scaling.json","w"))
