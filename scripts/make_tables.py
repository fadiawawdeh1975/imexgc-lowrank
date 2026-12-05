"""Generate LaTeX tables for the paper directly from the saved experiment results."""
import json, re, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results") + os.sep
OUT = os.path.join(HERE, "..", "tables") + os.sep
os.makedirs(OUT, exist_ok=True)
L = lambda f: json.load(open(R + f))

def num(x, d=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return "unst."
    if x == 0: return "0"
    return r"\num{%.*e}" % (d, x)
def rate(a, b): return "%.2f" % np.log2(a / b)
def write(name, s): open(OUT + name, "w").write(s); print("wrote", name)

# ---------------- Allen-Cahn: plain vs enlarged vs orthogonal at n=1024 -------------
rows = []
full_t = None
for line in open(R + "run1024.log"):
    if line.startswith("full"): full_t = float(line.split()[1]); continue
    m = re.match(r"(\w+) (\d) (\d+) time ([\d.]+) relerr ([\de.+-]+) nevals ([\de.+-]+) rankW max (\d+) aug max (\d+)", line)
    if m: rows.append(m.groups())
lab = {("deim", "1"): "plain DEIM", ("deim", "2"): r"enlarged DEIM ($\ell=2r$)", ("orth", "1"): "orthogonal"}
s = r"""\begin{tabular}{lrrrrr}
\toprule
explicit projection & $r$ & time [s] & rel.\ error & $N$-evaluations & $\max \hat r$\\
\midrule
"""
for p, e, r, t, err, nev, rw, ra in rows:
    s += f"{lab[(p,e)]} & {r} & {float(t):.1f} & {num(float(err))} & {num(float(nev))} & {ra}\\\\\n"
s += r"\midrule" + "\n" + f"full rank (FFT) & -- & {full_t:.1f} & -- & -- & --\\\\\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
write("ac_projection.tex", s)

# ---------------- Allen-Cahn: temporal convergence --------------------------------------
O = L("order.json"); dts = O["dts"]
s = r"\begin{tabular}{ll" + "c" * len(dts) + "c}\n\\toprule\nscheme & variant & " + " & ".join(f"$\\Delta t={d}$" for d in dts) + r" & rate\\" + "\n\\midrule\n"
for sch in ["IMEX1", "ARS222", "ARS443"]:
    for v, vl in [("full", "full rank"), ("deim2", "enlarged DEIM"), ("deim1", "plain DEIM")]:
        e = O["res"][f"{sch}/{v}"]["err"]
        s += f"{sch if v=='full' else ''} & {vl} & " + " & ".join(num(x) for x in e) + f" & {rate(e[-2], e[-1])}\\\\\n"
    s += r"\addlinespace" + "\n"
s += "\\bottomrule\n\\end{tabular}\n"
write("ac_order.tex", s)

# ---------------- Allen-Cahn: runtime scaling -------------------------------------------
sc = [l for l in open(R + "scaling.log") if l.strip()]
s = r"""\begin{tabular}{rrrrrr}
\toprule
$n$ & full rank [s] & orthogonal [s] & enlarged DEIM [s] & err.\ orth. & err.\ DEIM\\
\midrule
"""
for l in sc:
    n = int(l.split()[0])
    vals = [float(v) for v in re.findall(r"[-+]?\d*\.\d+(?:e[-+]?\d+)?", l)]
    full, _, d, de, o, oe = vals[0], 0, vals[1], vals[2], vals[3], vals[4]
    s += f"{n} & {full:.1f} & {o:.1f} & {d:.1f} & {num(oe)} & {num(de)}\\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
write("ac_scaling.tex", s)

# ---------------- Variable / high-contrast coefficient vs splitting ----------------------
V = L("vc_sweep_0.5_0.9.json")
def vc_block(title, dts, series):
    t = f"\\multicolumn{{{len(dts)+1}}}{{l}}{{\\emph{{{title}}}}}\\\\\n"
    for nm, e in series:
        t += nm + " & " + " & ".join("\\textbf{unst.}" if (x is None or x > 0.3) else num(x) for x in e) + "\\\\\n"
    return t
blocks = []
for a in ["0.5", "0.9"]:
    r = V["out"][a]["res"]; rho = V["out"][a]["rho"]
    blocks.append((f"$c=\\kappa(1+{a}\\sin x\\sin y)$, contrast {(1+float(a))/(1-float(a)):.0f}, $\\Delta t\\,\\lambda_{{\\max}}(\\mathcal{{L}})\\le {0.2*rho:.0f}$", V["dts"], [
        ("IMEX-GC ARS222 (low rank)", r["IMEX-GC ARS222 (low-rank, L implicit)"]),
        ("split IMEX ARS222, $c_0=\\kappa$", r["full ARS222, split (L1 explicit)"]),
        ("split ETD2RK, $c_0=\\kappa$", r["full ETD2RK, split"])]))
for g in ["1.5", "2.5"]:
    H = L(f"hc_sweep_{g}.json"); r = H["res"]
    blocks.append((f"$c=\\kappa\\exp({g}\\sin x\\sin y)$, contrast {H['contrast']:.0f}, $\\Delta t\\,\\lambda_{{\\max}}(\\mathcal{{L}})\\le {0.2*H['rho']:.0f}$", H["dts"], [
        ("IMEX-GC ARS222 (low rank)", r["IMEX-GC ARS222 (low-rank, L implicit)"]),
        ("split IMEX ARS222, $c_0=\\kappa$", r["full ARS222, split c0=gmean"]),
        ("split IMEX ARS222, $c_0=\\kappa\\cosh\\beta$", r["full ARS222, split c0=stab"]),
        ("split ETD2RK, $c_0=\\kappa$", r["full ETD2RK, split c0=gmean"]),
        ("split ETD2RK, $c_0=\\kappa\\cosh\\beta$", r["full ETD2RK, split c0=stab"])]))
nd = max(len(b[1]) for b in blocks)
s = "\\begin{tabular}{l" + "c" * nd + "}\n\\toprule\nmethod & " + " & ".join(f"$\\Delta t={d}$" for d in V["dts"]) + "\\\\\n\\midrule\n"
for i, (tt, dd, ser) in enumerate(blocks):
    ser = [(n, list(e) + [None] * 0) for n, e in ser]
    t = f"\\multicolumn{{{nd+1}}}{{l}}{{\\emph{{{tt}}}}}\\\\\n"
    for nm, e in ser:
        cells = ["\\textbf{unst.}" if (x is None or x > 0.3) else num(x) for x in e]
        cells += ["--"] * (nd - len(cells))
        t += nm + " & " + " & ".join(cells) + "\\\\\n"
    s += t + ("\\midrule\n" if i < len(blocks) - 1 else "")
s += "\\bottomrule\n\\end{tabular}\n"
write("vc_split.tex", s)

# ---------------- High-contrast cost scaling --------------------------------------------
s = r"""\begin{tabular}{rrrrrrr}
\toprule
$n$ & full rank [s] & IMEX-GC [s] & speed-up & rank & PCG it.\ (LR) & split ETD2RK [s]\\
\midrule
"""
for n in [256, 512, 1024, 2048]:
    h = L(f"hc_scaling_{n}.json")
    ft = f"{h['full']:.0f}" + ("$^{*}$" if h.get("full_extrap") else "")
    s += f"{n} & {ft} & {h['lr']:.0f} & {h['full']/h['lr']:.1f} & {h['lr_rank']} & {h['lr_pcg']:.1f} & {h['etd2_time']:.1f}\\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
write("hc_scaling.tex", s)

# ---------------- BGK 1d1v sweep ---------------------------------------------------------
B = L("bgk_sweep.json")
s = r"""\begin{tabular}{lccccccc}
\toprule
& \multicolumn{3}{c}{enlarged DEIM + LoMaC} & plain DEIM & orthogonal & naive corr. & no corr.\\
\cmidrule(lr){2-4}
$\varepsilon$ & error & drift & rank & error & error & error & error\\
\midrule
"""
for e in sorted(B, key=float, reverse=True):
    b = B[e]
    s += f"\\num{{{float(e):g}}} & {num(b['lomac']['err'])} & {num(b['lomac']['drift'])} & {b['lomac']['rend']} & {num(b['plain']['err'])} & {num(b['orth']['err'])} & {num(b['W']['err'])} & {num(b['W_nocons']['err'])}\\\\\n"
ev = np.mean([B[e]["orth"]["nevals"] / B[e]["lomac"]["nevals"] for e in B])
s += "\\bottomrule\n\\end{tabular}\n"
write("bgk1_sweep.tex", s); write("bgk1_evalratio.tex", f"{ev:.1f}")

# ---------------- BGK convergence tables -------------------------------------------------
def order_tab(blocks, dts, name):
    s = "\\begin{tabular}{ll" + "c" * len(dts) + "l}\n\\toprule\ncase & & " + " & ".join(f"$\\Delta t={d}$" for d in dts) + " & rates\\\\\n\\midrule\n"
    for cap, d in blocks:
        for k, kl in [("full", "full"), ("lowrank", "low rank")]:
            e = d[k]
            s += (cap if k == "full" else "") + f" & {kl} & " + " & ".join(num(x) for x in e) + " & " + ", ".join(rate(e[i], e[i+1]) for i in range(len(e)-1)) + "\\\\\n"
        s += "\\addlinespace\n"
    s += "\\bottomrule\n\\end{tabular}\n"; write(name, s)
Bo = L("bgk_order.json")
order_tab([(f"$\\varepsilon=\\num{{{float(e):g}}}$", Bo[e]) for e in ["1.0", "0.01", "1e-06"]], Bo["dts"], "bgk1_order.tex")
B2o = L("bgk2d_order.json")
blocks = [(f"$\\varepsilon=\\num{{{float(e):g}}}$, ill-prep.", B2o[e]) for e in ["1.0", "0.01", "1e-06"]]
blocks += [("$\\varepsilon=\\num{1e-6}$, ill-prep., cons.\\ $M$", L("bgk2d_order_ip_c.json")),
           ("$\\varepsilon=\\num{1e-6}$, well-prep., cons.\\ $M$", L("bgk2d_order_wp_c.json")),
           ("$\\varepsilon=\\num{1e-6}$, well-prep., plain $M$", L("bgk2d_order_wp.json")),
           ("$\\varepsilon=1$, $\\vartheta=10^{-11}$", L("bgk2d_order_tight_c.json"))]
order_tab(blocks, B2o["dts"], "bgk2_order.tex")

# ---------------- BGK 2d2v sweep ---------------------------------------------------------
S2 = {**L("bgk2d_sweep_1.0_1e-2.json"), **L("bgk2d_sweep_1e-4_1e-6.json")}
s = r"""\begin{tabular}{lccccccc}
\toprule
& \multicolumn{3}{c}{enlarged DEIM + LoMaC} & plain DEIM & orthogonal & no corr. & full rank\\
\cmidrule(lr){2-4}
$\varepsilon$ & error & drift & rank & error & error & error & drift\\
\midrule
"""
for e in sorted(S2, key=float, reverse=True):
    b = S2[e]
    s += f"\\num{{{float(e):g}}} & {num(b['lomac']['err'])} & {num(b['lomac']['drift'])} & {b['lomac']['rend']} & {num(b['plain']['err'])} & {num(b['orth']['err'])} & {num(b['nocons']['err'])} & {num(b['full']['drift'])}\\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
write("bgk2_sweep.tex", s)
ev2 = np.mean([S2[e]["orth"]["nevals"] / S2[e]["lomac"]["nevals"] for e in S2])
write("bgk2_evalratio.tex", f"{ev2:.1f}")

# ---------------- BGK 2d2v scaling -------------------------------------------------------
Sc = L("bgk2d_scaling.json")
s = r"""\begin{tabular}{lrrrrrr}
\toprule
grid & $N_xN_v$ & full rank [s] & orthogonal [s] & enlarged DEIM [s] & speed-up & error\\
\midrule
"""
for r in Sc:
    s += f"${r['nx']}^2\\times{r['nv']}^2$ & {num(r['N'],1)} & {r['full']:.3f} & {r['orth']:.3f} & {r['lomac']:.3f} & {r['full']/r['lomac']:.1f} & {num(r['lomac_err'])}\\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
write("bgk2_scaling.tex", s)

# ---------------- BGK 2d2v long time -----------------------------------------------------
s = r"""\begin{tabular}{lcccccccc}
\toprule
$\varepsilon$ & $\Delta t$ & $T$ & error $f$ & error $\rho$ & rank range & drift LR & drift full & time full / LR [s]\\
\midrule
"""
for e, dt in [("1.0", 0.006), ("0.01", 0.008), ("1e-06", 0.008)]:
    d = L(f"bgk2d_long_{e}.json")
    s += f"\\num{{{float(e):g}}} & {dt} & {d['t'][-1]:.1f} & {num(d['err'][-1])} & {num(d['err_rho'][-1])} & {min(d['rank'])}--{max(d['rank'])} & {num(max(d['drift_lr'][-1]))} & {num(max(d['drift_full'][-1]))} & {d['tfull']:.0f} / {d['tlr']:.0f}\\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
write("bgk2_long.tex", s)

# ---------------- BUC vs IMEX-GC ---------------------------------------------------------
def buc_tab(fname, outname, dimlabel):
    D = L(fname)
    s = r"""\begin{tabular}{lrrrccrcc}
\toprule
& \multicolumn{5}{c}{BUC (explicit RK4)} & \multicolumn{3}{c}{IMEX-GC (ARS(4,4,3))}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}
$\varepsilon$ & $\Delta t$ & steps & time [s] & error & drift & time [s] & error & drift\\
\midrule
"""
    for e in sorted(D, key=float, reverse=True):
        d = D[e]
        bt = f"{d['buc_time']:.1f}" + ("$^{*}$" if d.get("buc_extrap") else "")
        s += (f"\\num{{{float(e):g}}} & \\num{{{d['buc_dt']:.2g}}} & {d['buc_steps']} & {bt} & "
              f"{num(d.get('buc_err')) if d.get('buc_err') is not None else '--'} & "
              f"{num(d.get('buc_drift')) if d.get('buc_drift') is not None else '--'} & "
              f"{d['imex_time']:.1f} & {num(d['imex_err'])} & {num(d['imex_drift'])}\\\\\n")
    s += "\\bottomrule\n\\end{tabular}\n"
    write(outname, s)
buc_tab("buc_sweep_1d_1.0_1e-1_1e-2_1e-3_1e-4_1e-5_1e-6.json", "buc_1d.tex", "1d1v")
buc_tab("buc_sweep_2d_1.0_1e-2_1e-3_1e-4_1e-6.json", "buc_2d.tex", "2d2v")
