"""Sec. 5.1, Table 1: plain DEIM vs enlarged DEIM vs orthogonal projection (Allen-Cahn). Usage: python ac_compare_projections.py 1024 10 1e-12 > ../results/run1024.log"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, sys
from imexgc import core as imexgc
from imexgc.core import *
from imexgc.allen_cahn import AllenCahn, step_full_fast
n=int(sys.argv[1]); T=float(sys.argv[2]); dt=1e-2; rtw=float(sys.argv[3])
P=AllenCahn(n); A0=P.initial(); tab=tableau("ARS222")
t=time.time(); Uf=integrate(step_full_fast,A0,T,dt,prob=P,tab=tab); print("full %.2f"%(time.time()-t))
Xa,sa,Ya=np.linalg.svd(A0)
for proj,ext in [("deim",1),("deim",2),("orth",1)]:
  for r in [6,9]:
    imexgc.STATS["rank_W"].clear(); imexgc.STATS["rank_aug"].clear()
    U0=(Xa[:,:r],np.diag(sa[:r]),Ya[:r].T); E0=(Xa[:,:ext*r],Ya[:ext*r].T)
    P.nevals=0; t=time.time()
    U=integrate(step_lowrank,U0,T,dt,prob=P,tab=tab,tol=1e-14,rmax=r,proj=proj,ext=ext,E=E0,rtol_w=rtw)
    print(proj,ext,r,"time %.2f"%(time.time()-t),"relerr %.3e"%(np.linalg.norm(to_full(U)-Uf)/np.linalg.norm(Uf)),"nevals %.2e"%P.nevals,
          "rankW max %d aug max %d"%(max(imexgc.STATS["rank_W"]),max(imexgc.STATS["rank_aug"])),flush=True)
