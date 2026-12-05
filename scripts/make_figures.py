"""Regenerate the four figures of the paper (PDF) from results/ into figures/."""
import os
HERE=os.path.dirname(os.path.abspath(__file__))
RES=os.path.join(HERE,"..","results")+os.sep
OUT=os.path.join(HERE,"..","figures")+os.sep
os.makedirs(OUT,exist_ok=True)

# ---- Figures 1, 3, 4 ----
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"lines.linewidth":2})
C=["#257de0","#f47230","#00b894"]
# 1) Allen-Cahn scaling only
s=json.load(open(RES+"scaling.json")); ns=np.array([int(k) for k in s])
fig,ax=plt.subplots(figsize=(5.2,3.8))
for i,(k,lab) in enumerate([("full","full rank (FFT)"),("orth","low rank, orthogonal projection"),("deim2","low rank, enlarged DEIM")]):
    ax.loglog(ns,[s[str(n)][k][0] for n in ns],"o-",color=C[i],ms=6,label=lab)
ax.set_xscale("log",base=2); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off()
ax.set_xlabel("grid points per dimension $n$"); ax.set_ylabel("wall time [s]"); ax.legend(fontsize=8.5,frameon=False,loc="upper left")
fig.tight_layout(); fig.savefig(OUT+"allen_cahn_scaling.pdf"); plt.close(fig)
# 2) BGK 2d2v long-time (no convergence panel)
Cl={"1.0":"#257de0","0.01":"#f47230","1e-06":"#00b894"}
fig=plt.figure(figsize=(12,7.2)); gs=fig.add_gridspec(2,3)
ae=fig.add_subplot(gs[0,0:2]); ar=fig.add_subplot(gs[0,2]); ad=fig.add_subplot(gs[1,0]); a1=fig.add_subplot(gs[1,1]); a2=fig.add_subplot(gs[1,2])
for e in ["1.0","0.01","1e-06"]:
    R=json.load(open(RES+f"bgk2d_long_{e}.json")); t=np.array(R["t"]); lab=f"ε = {float(e):g}"
    ae.semilogy(t,R["err"],"-",color=Cl[e],label=lab+", f"); ae.semilogy(t,R["err_rho"],":",color=Cl[e],lw=1.5,label=lab+", ρ")
    ar.plot(t,R["rank"],"-",color=Cl[e],label=lab)
    ad.semilogy(t,[max(d) for d in R["drift_lr"]],"-",color=Cl[e],label=lab+", low rank")
    ad.semilogy(t,[max(d) for d in R["drift_full"]],"--",color=Cl[e],lw=1.2,label=lab+", full rank")
ae.set_xlabel("t"); ae.set_ylabel("relative error vs full rank"); ae.legend(fontsize=8,frameon=False,ncol=3,loc="lower right")
ar.set_xlabel("t"); ar.set_ylabel("rank"); ar.legend(fontsize=8,frameon=False)
ad.set_xlabel("t"); ad.set_ylabel("max relative drift"); ad.legend(fontsize=6.5,frameon=False,loc="lower right")
S=np.load(RES+"bgk2d_long_rho_1e-06_10.npy"); nx=32
im=a1.imshow(S[1].reshape(nx,nx).T,origin="lower",extent=[0,2*np.pi,0,2*np.pi],cmap="Blues"); a1.set_title("ρ at t ≈ 10, ε = 1e-6 (low rank)",fontsize=9.5); plt.colorbar(im,ax=a1,fraction=0.046)
d=S[1]-S[0]; im=a2.imshow(d.reshape(nx,nx).T,origin="lower",extent=[0,2*np.pi,0,2*np.pi],cmap="RdBu_r",vmin=-np.abs(d).max(),vmax=np.abs(d).max()); a2.set_title("ρ: low rank − full rank",fontsize=9.5); plt.colorbar(im,ax=a2,fraction=0.046)
for a in (a1,a2): a.grid(False); a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$")
fig.tight_layout(); fig.savefig(OUT+"bgk2d_long.pdf"); plt.close(fig)
# 3) BUC cost only
fig,ax=plt.subplots(figsize=(5.4,3.9))
for k,(f,lab,mk,ls) in enumerate([("buc_sweep_1d_1.0_1e-1_1e-2_1e-3_1e-4_1e-5_1e-6.json","1d1v","o","-"),("buc_sweep_2d_1.0_1e-2_1e-3_1e-4_1e-6.json","2d2v","s","--")]):
    D=json.load(open(RES+f)); ks=sorted(D,key=float); e=np.array([float(x) for x in ks])
    bt=np.array([D[x]["buc_time"] for x in ks]); ext=np.array([D[x].get("buc_extrap",False) for x in ks])
    ax.loglog(e,bt,ls,marker=mk,color="#f47230",ms=6,label=f"BUC, {lab}")
    if ext.any(): ax.loglog(e[ext],bt[ext],mk,color="#f47230",ms=8,mfc="white")
    ax.loglog(e,[D[x]["imex_time"] for x in ks],ls,marker=mk,color="#257de0",ms=6,label=f"IMEX-GC, {lab}")
ax.invert_xaxis(); ax.set_xlabel("ε (Knudsen number)"); ax.set_ylabel("wall time [s]"); ax.legend(fontsize=8.5,frameon=False,loc="upper left")
fig.tight_layout(); fig.savefig(OUT+"buc_cost.pdf"); plt.close(fig)

# ---- Figure 2 ----
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"lines.linewidth":2})
C={"gc":"#257de0","split":"#f47230","etd":"#00b894","etd1":"#f2a600"}
a=json.load(open(RES+"vc_sweep_0.5_0.9.json")); dA=np.array(a["dts"])
panels=[("mild: c = κ(1+0.9 sin x sin y)\ncontrast 19, Δt·ρ ≤ 50",dA,{
   "IMEX-GC ARS222, low-rank, L implicit":(a["out"]["0.9"]["res"]["IMEX-GC ARS222 (low-rank, L implicit)"],C["gc"],"-","o"),
   "split IMEX ARS222":(a["out"]["0.9"]["res"]["full ARS222, split (L1 explicit)"],C["split"],"--","s"),
   "split ETD2RK":(a["out"]["0.9"]["res"]["full ETD2RK, split"],C["etd"],"--","^")})]
for g in ["1.5","2.5"]:
  h=json.load(open(RES+f"hc_sweep_{g}.json")); r=h["res"]
  panels.append((f"high contrast: c = κ exp({g} sin x sin y)\ncontrast {h['contrast']:.0f}, Δt·ρ ≤ {0.2*h['rho']:.0f}",np.array(h["dts"]),{
   "IMEX-GC ARS222, low-rank, L implicit":(r["IMEX-GC ARS222 (low-rank, L implicit)"],C["gc"],"-","o"),
   "split IMEX ARS222 (c0 = cosh γ, stabilized)":(r["full ARS222, split c0=stab"],C["split"],"--","s"),
   "split ETD2RK (c0 = cosh γ, stabilized)":(r["full ETD2RK, split c0=stab"],C["etd"],"--","^"),
   "split ETD2RK / IMEX (c0 = 1): blow up at all Δt":([None]*len(h["dts"]),C["etd"],":","x")}))
fig,axs=plt.subplots(1,3,figsize=(13.5,4.4),sharey=True)
for ax,(title,dts,series) in zip(axs,panels):
  top=3e-1
  ax.set_xlim(dts.min()*0.8,dts.max()*1.25)
  for lab,(e,col,ls,mk) in series.items():
    e=[np.nan if v is None else v for v in e]; e=np.array(e,float)
    if np.all(np.isnan(e)):
      ax.text(0.03,0.90,"c0 = 1 (natural choice): split IMEX and\nsplit ETD2RK unstable at every Δt",transform=ax.transAxes,fontsize=7.5,color="#b03a00",va="top")
      continue
    ok=~np.isnan(e)&(e<top); ax.loglog(dts[ok],e[ok],ls=ls,marker=mk,color=col,ms=6,label=lab)
    bad=~ok
    if bad.any(): ax.plot(dts[bad],[top]*bad.sum(),"x",color=col,ms=9,mew=2)
  ax.axhline(top,color="#bbbbbb",lw=0.8); ax.text(0.02,0.985,"× = unstable / O(1) error",transform=ax.transAxes,fontsize=7.5,color="#777",va="top")
  ax.set_title(title,fontsize=9.5); ax.set_xlabel("Δt"); ax.set_xticks(dts); ax.set_xticklabels([str(d) for d in dts],fontsize=8); ax.minorticks_off()
  ax.legend(fontsize=7.3,frameon=False,loc="lower right")
axs[0].set_ylabel("relative error at T=2 (n=256)"); axs[0].set_ylim(1e-5,6e-1)
fig.suptitle("Variable-coefficient Allen–Cahn: whole operator implicit (IMEX-GC) vs. splitting L = L0 + L1 with L1 explicit (best case for PERK-type methods, full rank)",fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"varcoeff_results.pdf")

print("figures written to", OUT)
