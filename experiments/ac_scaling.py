"""Sec. 5.1, Fig. 1: run time versus grid size n. Usage: python ac_scaling.py > ../results/scaling.log"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json
from imexgc.core import *
from imexgc.allen_cahn import AllenCahn, step_full_fast
T=2.0; dt=1e-2; r=6; tab=tableau("ARS222"); out={}
for n in [256,512,1024,2048]:
  P=AllenCahn(n); A0=P.initial()
  t=time.time(); Uf=integrate(step_full_fast,A0,T,dt,prob=P,tab=tab); tf=time.time()-t
  Xa,sa,Ya=np.linalg.svd(A0); row={"full":[tf,0]}
  for meth,proj,ext in [("deim2","deim",2),("orth","orth",1)]:
    U0=(Xa[:,:r],np.diag(sa[:r]),Ya[:r].T); E0=(Xa[:,:ext*r],Ya[:ext*r].T)
    t=time.time(); U=integrate(step_lowrank,U0,T,dt,prob=P,tab=tab,tol=1e-14,rmax=r,proj=proj,ext=ext,E=E0)
    row[meth]=[time.time()-t, np.linalg.norm(to_full(U)-Uf)/np.linalg.norm(Uf)]
  out[n]=row; print(n,row,flush=True)
json.dump(out,open(RES+"scaling.json","w"))
