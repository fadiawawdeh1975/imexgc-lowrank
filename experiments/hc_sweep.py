"""Sec. 5.2, Fig. 2 (right): high-contrast coefficient c = kappa*exp(gamma sin x sin y). Usage: python hc_sweep.py 1.5 ; python hc_sweep.py 2.5"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, json, time, sys
from imexgc import varcoeff as V
from imexgc.core import tableau, to_full, truncate_svals
n=256; T=2.0; gamma=float(sys.argv[1])
dts=[0.2,0.1,0.05,0.025,0.0125]
P=V.HighContrastAC(n,gamma=gamma,c0=1.0)
Pst=V.HighContrastAC(n,gamma=gamma,c0=np.cosh(gamma))
A0=P.initial()
t=time.time(); V.pcg.iters.clear()
Uref=V.integrate(V.step_full_vc,A0,T,5e-3,prob=P,tab=tableau("ARS443")); nr=np.linalg.norm(Uref)
rho=0.01*np.exp(gamma)*8/P.h**2
print(f"gamma={gamma} contrast={P.cmax/P.cmin:.0f} q={P.q} rho~{rho:.0f} dt*rho(0.2)={0.2*rho:.0f} ref {time.time()-t:.0f}s pcg it {np.mean(V.pcg.iters):.1f}",flush=True)
Xa,sa,Ya=np.linalg.svd(A0); tol=1e-10*nr; r0=truncate_svals(sa,tol)
U0=(Xa[:,:r0],np.diag(sa[:r0]),Ya[:r0].T); E0=(Xa[:,:2*r0],Ya[:2*r0].T)
meths={
 "IMEX-GC ARS222 (low-rank, L implicit)": lambda dt: V.integrate(V.step_lowrank_vc,U0,T,dt,lowrank=True,prob=P,tab=tableau("ARS222"),tol=tol,ext=2,E=E0),
 "full ARS222, L implicit": lambda dt: V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tableau("ARS222")),
 "full ARS222, split c0=gmean": lambda dt: V.integrate(V.step_full_vc,A0,T,dt,prob=P,tab=tableau("ARS222"),split=True),
 "full ARS222, split c0=stab": lambda dt: V.integrate(V.step_full_vc,A0,T,dt,prob=Pst,tab=tableau("ARS222"),split=True),
 "full ETD2RK, split c0=gmean": lambda dt: V.integrate(V.step_etd,A0,T,dt,prob=P,order=2),
 "full ETD2RK, split c0=stab": lambda dt: V.integrate(V.step_etd,A0,T,dt,prob=Pst,order=2),
 "full ETD1, split c0=stab": lambda dt: V.integrate(V.step_etd,A0,T,dt,prob=Pst,order=1),
}
res={}
for name,f in meths.items():
  errs=[]; t0=time.time(); ranks=[]
  for dt in dts:
    U=f(dt)
    if U is None: errs.append(None); continue
    Uf=to_full(U) if isinstance(U,tuple) else U
    if isinstance(U,tuple): ranks.append(U[0].shape[1])
    errs.append(float(np.linalg.norm(Uf-Uref)/nr))
  res[name]=errs
  print(f"  {name:40s}", " ".join("  blowup " if e is None else f"{e:.2e}" for e in errs), f"({time.time()-t0:.0f}s)", ranks if ranks else "",flush=True)
json.dump({"dts":dts,"gamma":gamma,"contrast":P.cmax/P.cmin,"rho":rho,"res":res},open(RES+f"hc_sweep_{gamma}.json","w"))
