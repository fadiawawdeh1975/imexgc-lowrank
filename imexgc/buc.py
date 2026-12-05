"""
Basis-update-and-collocate (BUC) integrator of Dektor & Einkemmer (arXiv:2411.15990, Sec. 3.2)
for the BGK problems of bgk1d.py / bgk2d.py (same problem interface).

One step t0 -> t1 = t0 + dt, f0 = X0 S0 V0^T:
  K-step: J = DEIM(V0);  K' = h(K V0^T)[:, J] V0[J,:]^{-T},  K(t0) = X0 S0;   Xh = orth[K(t1), X0]
  L-step: I = DEIM(X0);  L' = h(X0 L^T)[I, :]^T X0[I,:]^{-T}, L(t0) = V0 S0^T; Vh = orth[L(t1), V0]
  S-step: Ih = DEIM(Xh) (2r), Jh = DEIM(Vh) (2r), Sh(t0) = (Xh^T X0) S0 (Vh^T V0)^T,
          Sh' = Xh[Ih,:]^{-1} h(Xh Sh Vh^T)[Ih, Jh] Vh[Jh,:]^{-T}
  truncation of Sh (tolerance theta).
Each substep: one explicit RK4 step of size dt (as in the paper). No conservation correction.
h(f) = transport(f) + (M[f] - f)/eps; only the needed rows/columns/blocks are formed.
"""
import numpy as np
from .core import qdeim, truncate_svals


def _T_parts(P, X, S, Y):
    """transport of X S Y^T as terms (Lf, C, Rf) with sum Lf C Rf^T."""
    return P.T_terms((X, S, Y))


def h_cols(P, X, S, Y, J):
    T = sum(Lf @ C @ Rf[J].T for Lf, C, Rf in _T_parts(P, X, S, Y))
    fJ = X @ S @ Y[J].T
    m = X @ (S @ (Y.T @ P.Qm))
    return T + (P.maxwellian(m, J=J) - fJ) / P.eps


def h_rows(P, X, S, Y, I):
    T = sum(Lf[I] @ C @ Rf.T for Lf, C, Rf in _T_parts(P, X, S, Y))
    fI = X[I] @ S @ Y.T
    mI = X[I] @ (S @ (Y.T @ P.Qm))
    return T + (P.maxwellian(mI) - fI) / P.eps


def h_block(P, X, S, Y, I, J):
    T = sum(Lf[I] @ C @ Rf[J].T for Lf, C, Rf in _T_parts(P, X, S, Y))
    fIJ = X[I] @ S @ Y[J].T
    mI = X[I] @ (S @ (Y.T @ P.Qm))
    return T + (P.maxwellian(mI, J=J) - fIJ) / P.eps


def rk4(F, y, dt):
    k1 = F(y); k2 = F(y + 0.5 * dt * k1); k3 = F(y + 0.5 * dt * k2); k4 = F(y + dt * k3)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def step_buc(P, U, dt, tol, rmax=None):
    X0, S0, V0 = U
    r = X0.shape[1]
    Ir = np.eye(r)
    # K-step
    J = qdeim(V0)
    VJinvT = np.linalg.inv(V0[J]).T
    K1 = rk4(lambda K: h_cols(P, K, Ir, V0, J) @ VJinvT, X0 @ S0, dt)
    Xh, _ = np.linalg.qr(np.hstack([K1, X0]))
    # L-step
    I = qdeim(X0)
    XIinvT = np.linalg.inv(X0[I]).T
    L1 = rk4(lambda L: h_rows(P, X0, Ir, L, I).T @ XIinvT, V0 @ S0.T, dt)
    Vh, _ = np.linalg.qr(np.hstack([L1, V0]))
    # S-step (collocation on 2r indices of the augmented bases)
    Ih, Jh = qdeim(Xh), qdeim(Vh)
    XIh_inv = np.linalg.inv(Xh[Ih])
    VJh_invT = np.linalg.inv(Vh[Jh]).T
    Sh0 = (Xh.T @ X0) @ S0 @ (Vh.T @ V0).T
    Sh1 = rk4(lambda S: XIh_inv @ h_block(P, Xh, S, Vh, Ih, Jh) @ VJh_invT, Sh0, dt)
    # truncation
    Uu, s, Vt = np.linalg.svd(Sh1)
    rr = truncate_svals(s, tol, rmax)
    return Xh @ Uu[:, :rr], np.diag(s[:rr]), Vh @ Vt[:rr].T
