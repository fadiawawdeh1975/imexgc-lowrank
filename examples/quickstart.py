"""Quick start: Allen-Cahn with plain DEIM, enlarged DEIM (IMEX-GC) and orthogonal projection."""
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from imexgc.core import tableau, integrate, step_lowrank, truncate_svals, to_full
from imexgc.allen_cahn import AllenCahn, step_full_fast

P = AllenCahn(256)                       # periodic Allen-Cahn, kappa = 0.01
A0 = P.initial(); tab = tableau("ARS222"); T, dt = 2.0, 0.05
Uref = integrate(step_full_fast, A0, T, dt, prob=P, tab=tab)      # full-rank IMEX reference
nr = np.linalg.norm(Uref); tol = 1e-8 * nr
X, s, Yt = np.linalg.svd(A0); r = truncate_svals(s, tol)

for label, proj, ext in [("plain DEIM", "deim", 1), ("IMEX-GC (enlarged DEIM)", "deim", 2), ("orthogonal", "orth", 1)]:
    U0 = (X[:, :r], np.diag(s[:r]), Yt[:r].T)
    E0 = (X[:, :ext * r], Yt[:ext * r].T)          # initial interpolation basis
    U = integrate(step_lowrank, U0, T, dt, prob=P, tab=tab, tol=tol, proj=proj, ext=ext, E=E0)
    print(f"{label:25s} rank {U[0].shape[1]:3d}   rel. error vs full rank {np.linalg.norm(to_full(U) - Uref) / nr:.2e}")
