"""Sec. 5.5, Fig. 3: long-time runs. Usage: python bgk2d_long.py <eps> [T]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json, sys
from imexgc import bgk1d as B
from imexgc.bgk2d import BGK2D
from imexgc.core import tableau, to_full
eps=float(sys.argv[1]); T=float(sys.argv[2]) if len(sys.argv)>2 else 10.0
tab=tableau("ARS443"); dt=0.008; n=int(round(T/dt)); every=int(round(0.25/dt))
P=BGK2D(eps=eps); F0=P.initial(); m0=P.moments_full(F0).sum(0); scale=np.array([m0[0]]*3+[m0[3]])
tol=1e-6*np.linalg.norm(F0); X,s,Yt=np.linalg.svd(F0); r0=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
U=(X[:,:r0],np.diag(s[:r0]),Yt[:r0].T); F=F0.copy()
rec={"t":[],"err":[],"err_rho":[],"rank":[],"drift_lr":[],"drift_full":[],"tfull":0.0,"tlr":0.0,"eps":eps,"blowup":None}
Ux=None
for i in range(1,n+1):
  t0=time.time(); F=B.step_full(P,F,dt,tab); rec["tfull"]+=time.time()-t0
  t0=time.time(); U=B.step_lowrank(P,U,dt,tab,tol,conserve="lomac"); rec["tlr"]+=time.time()-t0
  if not (np.all(np.isfinite(F)) and np.all(np.isfinite(U[1]))):
    rec["blowup"]=i*dt; print("blowup at t=",i*dt,flush=True); break
  if i%every==0:
    Uf=to_full(U); mf=P.moments_full(F); mu=P.moments_full(Uf)
    rec["t"].append(i*dt); rec["err"].append(float(np.linalg.norm(Uf-F)/np.linalg.norm(F)))
    rec["err_rho"].append(float(np.linalg.norm(mu[:,0]-mf[:,0])/np.linalg.norm(mf[:,0])))
    rec["rank"].append(U[0].shape[1])
    rec["drift_lr"].append((np.abs(mu.sum(0)-m0)/scale).tolist()); rec["drift_full"].append((np.abs(mf.sum(0)-m0)/scale).tolist())
    print(f"t={i*dt:.2f} err {rec['err'][-1]:.2e} rho {rec['err_rho'][-1]:.2e} rank {U[0].shape[1]} drift lr {max(rec['drift_lr'][-1]):.1e} full {max(rec['drift_full'][-1]):.1e} | time full {rec['tfull']:.0f}s lr {rec['tlr']:.0f}s",flush=True)
    if i%(4*every)==0:
      np.save(RES+f"bgk2d_long_rho_{eps}_{i*dt:.0f}.npy",np.stack([mf[:,0],mu[:,0]]))
    json.dump(rec,open(RES+f"bgk2d_long_{eps}.json","w"))
json.dump(rec,open(RES+f"bgk2d_long_{eps}.json","w"))
