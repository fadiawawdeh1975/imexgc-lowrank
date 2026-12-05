"""Sec. 5.2, Fig. 2 (left): smooth variable coefficient, IMEX-GC vs split IMEX / ETD2RK. Usage: python vc_sweep.py 0.5 0.9"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, json, time, sys
from imexgc import varcoeff as V
from imexgc.core import tableau, to_full, truncate_svals
n=256; T=2.0; kappa=0.01
dts=[0.2,0.1,0.05,0.025,0.0125,0.00625]
alphas=[float(a) for a in sys.argv[1:]] or [0.5,0.9]
out={}
for alpha in alphas:
  P=V.VarCoeffAllenCahn(n,kappa=kappa,alpha=alpha); A0=P.initial()
  Uref=V.integrate(V.step_full_vc,A0,T,2.5e-3,prob=P,tab=tableau("ARS443")); nr=np.linalg.norm(Uref)
  rho=np.max(np.abs(np.linalg.eigvalsh(P.terms[0][0].toarray())))*2*(1+alpha)
  print(f"alpha={alpha}: rho(L)~{rho:.0f}, dt*rho at dt=0.2: {0.2*rho:.0f}",flush=True)
  Xa,sa,Ya=np.linalg.svd(A0); tol=1e-10*nr; r0=truncate_svals(sa,tol)
  U0=(Xa[:,:r0],np.diag(sa[:r0]),Ya[:r0].T); E0=(Xa[:,:2*r0],Ya[:2*r0].T)
  meths={
   "IMEX-GC ARS222 (low-rank, L implicit)": lambda dt: V.integrate(V.step_lowrank_vc,U0,T,dt,lowrank=True,prob=P,tab=tableau("ARS222"),tol=tol,ext=2,E=E0),
   "IMEX-GC ARS443 (low-rank, L implicit)": lambda dt: V.integrate(V.step_lowrank_vc,U0,T,dt,lowrank=True,prob=P,tab=tableau("ARS443"),tol=tol,ext=2,E=E0),
   "full ARS443, L implicit": lambda dt: V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tableau("ARS443")),
   "full ARS222, split (L1 explicit)": lambda dt: V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tableau("ARS222"),split=True),
   "full ARS443, split (L1 explicit)": lambda dt: V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tableau("ARS443"),split=True),
   "full ETD1, split": lambda dt: V.integrate(V.step_etd,A0,T,dt,prob=P,order=1),
   "full ETD2RK, split": lambda dt: V.integrate(V.step_etd,A0,T,dt,prob=P,order=2),
  }
  res={}
  for name,f in meths.items():
    errs=[]; t0=time.time()
    for dt in dts:
      U=f(dt)
      if U is None: errs.append(None); continue
      Uf=to_full(U) if isinstance(U,tuple) else U
      errs.append(float(np.linalg.norm(Uf-Uref)/nr))
    res[name]=errs
    print(f"  {name:40s}", " ".join("  blowup " if e is None else f"{e:.2e}" for e in errs), f"({time.time()-t0:.0f}s)",flush=True)
  out[str(alpha)]={"rho":rho,"res":res}
json.dump({"dts":dts,"out":out},open(RES+f"vc_sweep_{'_'.join(map(str,alphas))}.json","w"))
