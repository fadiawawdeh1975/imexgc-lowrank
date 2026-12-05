"""Sec. 5.6, Table 9 and Fig. 4: comparison with the BUC integrator. Usage: python buc_sweep.py 1d 1.0 1e-1 1e-2 1e-3 1e-4 1e-5 1e-6 ; python buc_sweep.py 2d 1.0 1e-2 1e-3 1e-4 1e-6"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
import numpy as np, time, json, sys
from imexgc import bgk1d as B, buc
from imexgc.bgk2d import BGK2D
from imexgc.core import tableau, to_full, compress
dim=sys.argv[1]; epss=[float(e) for e in sys.argv[2:]]
tab=tableau("ARS443")
if dim=="1d":
    make=lambda e: B.BGK1D(eps=e); T=0.5; dt_imex=0.005; dt_ref=2.5e-4; dt_cap=0.005; max_full_steps=10**7
else:
    make=lambda e: BGK2D(eps=e); T=0.2; dt_imex=0.008; dt_ref=1e-3; dt_cap=0.008; max_full_steps=3000
def init_lr(P,F0,tol):
    X,s,Yt=np.linalg.svd(F0,full_matrices=False); r=int(np.sum(np.sqrt(np.cumsum(s[::-1]**2))[::-1]>tol))
    return (X[:,:r],np.diag(s[:r]),Yt[:r].T)
def stable(U0,stepper,dt,nsteps):
    U=U0; n0=np.linalg.norm(U0[1])
    try:
        with np.errstate(all="ignore"):
            for i in range(nsteps):
                U=stepper(U,dt)
                if not np.all(np.isfinite(U[1])) or np.linalg.norm(U[1])>2*n0: return False
    except (ValueError, np.linalg.LinAlgError):
        return False
    return True
out={}
for eps in epss:
    P=make(eps); F0=P.initial(); m0=P.moments_full(F0).sum(0); scale=np.array([m0[0]]*(len(m0)-1)+[m0[-1]])
    tol=1e-6*np.linalg.norm(F0); U0=init_lr(P,F0,tol)
    t=time.time(); Fr=F0.copy()
    for i in range(int(round(T/dt_ref))): Fr=B.step_full(P,Fr,dt_ref,tab)
    nr=np.linalg.norm(Fr); row={"T":T}
    # ---- BUC: largest stable dt
    cands=sorted({d for d in [dt_cap,0.8*dt_cap,0.6*dt_cap,0.5*dt_cap,0.4*dt_cap]+[c*eps for c in (2.7,2.4,2.0,1.6,1.2,0.8)] if d<=dt_cap},reverse=True)
    bstep=lambda U,dt: buc.step_buc(P,U,dt,tol)
    dtb=None
    for d in cands:
        if not stable(U0,bstep,d,min(int(round(T/d)),300)): continue
        nb=int(round(T/d))
        if nb>max_full_steps: dtb=d; break
        try:
            with np.errstate(all="ignore"):
                U=U0; t=time.time()
                for i in range(nb): U=bstep(U,d)
                tb=time.time()-t; Uf=to_full(U)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.all(np.isfinite(Uf)): continue
        err=float(np.linalg.norm(Uf-Fr)/nr)
        if err>1e-2: continue
        dtb=d; row.update(buc_time=tb,buc_extrap=False,buc_err=err,
                   buc_drift=float(np.max(np.abs(P.moments_full(Uf).sum(0)-m0)/scale)),buc_rank=U[0].shape[1])
        break
    nb=int(round(T/dtb)); row["buc_dt"]=dtb; row["buc_steps"]=nb
    if "buc_time" in row:
        pass
    else:
        U=U0; nt=200; t=time.time()
        for i in range(nt): U=bstep(U,dtb)
        row.update(buc_time=(time.time()-t)*nb/nt,buc_extrap=True,buc_err=None,buc_drift=None,buc_rank=U[0].shape[1])
    # ---- IMEX-GC at its fixed step
    V=U0; ni=int(round(T/dt_imex)); t=time.time()
    for i in range(ni): V=B.step_lowrank(P,V,dt_imex,tab,tol,conserve="lomac")
    ti=time.time()-t; Vf=to_full(V)
    row.update(imex_dt=dt_imex,imex_steps=ni,imex_time=ti,imex_err=float(np.linalg.norm(Vf-Fr)/nr),
               imex_drift=float(np.max(np.abs(P.moments_full(Vf).sum(0)-m0)/scale)),imex_rank=V[0].shape[1])
    out[str(eps)]=row
    print(f"{dim} eps={eps:g}: BUC dt={dtb:.3g} steps={nb} time={row['buc_time']:.1f}s{'*' if row['buc_extrap'] else ''} err={row['buc_err']} drift={row['buc_drift']} rank={row['buc_rank']} | IMEX-GC dt={dt_imex} steps={ni} time={ti:.1f}s err={row['imex_err']:.2e} drift={row['imex_drift']:.1e} rank={row['imex_rank']}",flush=True)
    json.dump(out,open(RES+f"buc_sweep_{dim}_{'_'.join(sys.argv[2:])}.json","w"))
