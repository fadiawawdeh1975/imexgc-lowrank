"""
IMEX-GC for non-separable ("generalized Sylvester") stiff operators

    U' = L(U) + N(U),    L(U) = sum_k A_k U B_k ,   A_k, B_k symmetric,
                         L self-adjoint and negative semidefinite.

The first two terms must be the constant-coefficient Sylvester part
(L0(U) = Ax0 U + U Ay0), which has fast solves and serves as preconditioner.
Implicit K/L/S (and full-rank) solves use preconditioned CG.

Also contains split competitors: L0 implicit/exponential, L1 = L - L0 explicit.
"""
import numpy as np
import scipy.sparse as sp
from .core import (compress, qdeim, tableau, truncate_svals, to_full,
                    _reduced_basis, N_oblique)

# ----------------------------------------------------------------------------
def pcg(Aop, b, Minv, tol=1e-10, maxit=300):
    x = Minv(b)
    r = b - Aop(x)
    z = Minv(r)
    p = z.copy()
    rz = np.vdot(r, z)
    nb = np.linalg.norm(b)
    for it in range(maxit):
        if np.linalg.norm(r) <= tol * nb:
            break
        Ap = Aop(p)
        a = rz / np.vdot(p, Ap)
        x += a * p
        r -= a * Ap
        z = Minv(r)
        rz_new = np.vdot(r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    pcg.iters.append(it)
    return x


pcg.iters = []


def _mul(A, X):
    return X if A is None else A @ X


class VarCoeffAllenCahn:
    """u_t = div(c grad u) + u - u^3,  c = kappa (1 + alpha s(x) s(y)), periodic
    [0,2pi]^2, conservative FD.  L(U) = kappa(D U + U D)
                                      + alpha kappa (Gx U Sy + Sx U Gy)."""

    def __init__(self, n, kappa=0.01, alpha=0.5, s=np.sin):
        self.n, self.kappa, self.alpha = n, kappa, alpha
        h = 2 * np.pi / n
        self.h = h
        x = h * np.arange(n)
        e = np.ones(n)
        Bf = sp.diags([-e, e[:-1]], [0, 1], shape=(n, n), format="lil")
        Bf[n - 1, 0] = 1.0
        Bf = (Bf / h).tocsr()                      # forward difference
        D = -(Bf.T @ Bf)
        G = -(Bf.T @ sp.diags(s(x + h / 2)) @ Bf)  # d/dx s(x) d/dx
        S = sp.diags(s(x))
        self.terms = [(kappa * D, None), (None, kappa * D),
                      ((alpha * kappa * G).tocsr(), S.tocsr()),
                      (S.tocsr(), (alpha * kappa * G).tocsr())]
        k = np.arange(n)
        self.lam = kappa * (2 * np.cos(2 * np.pi * k / n) - 2) / h ** 2
        self.x = x
        self.nevals = 0

    # ---- nonlinearity -----------------------------------------------------
    def N_entries(self, B, I=None, J=None):
        self.nevals += B.size
        return B - B ** 3

    # ---- full-rank operators ---------------------------------------------
    def L_full(self, U, which="all"):
        T = self._terms(which)
        out = np.zeros_like(U)
        for A, B in T:
            out += _mul(A, _mul(B, U.T).T)
        return out

    def _terms(self, which):
        return {"all": self.terms, "L0": self.terms[:2],
                "L1": self.terms[2:]}[which]

    def solve_L0_full(self, W, g):
        Wh = np.fft.fft2(W)
        Wh /= 1 - g * (self.lam[:, None] + self.lam[None, :])
        return np.real(np.fft.ifft2(Wh))

    def solve_full(self, W, g, which="all"):
        if which == "L0":
            return self.solve_L0_full(W, g)
        return pcg(lambda U: U - g * self.L_full(U), W,
                   lambda R: self.solve_L0_full(R, g))

    # ---- low-rank pieces ----------------------------------------------------
    def L_terms(self, U, c, which="all"):
        X, S, Y = U
        return [(_mul(A, X), c * S, _mul(B, Y)) for A, B in self._terms(which)]

    def _shifted_fft(self, B, mu, g):
        Bh = np.fft.fft(B, axis=0)
        Bh /= 1 - g * (self.lam[:, None] + mu[None, :])
        return np.real(np.fft.ifft(Bh, axis=0))

    def solve_K(self, R, Y0, g, side, which="all"):
        """K - g sum_k A_k K (Y0^T B_k Y0) = R   (side 'y' swaps A_k <-> B_k)."""
        T = self._terms(which)
        if side == "y":
            T = [(B, A) for A, B in T]
        Ms = [None if B is None else Y0.T @ (B @ Y0) for _, B in T]
        # preconditioner: the constant-coefficient pair (first two terms)
        M0 = Y0.T @ (self.terms[0][0] @ Y0)        # kappa D projected
        mu, P = np.linalg.eigh(M0)

        def Minv(Rr):
            return self._shifted_fft(Rr @ P, mu, g) @ P.T

        def Aop(K):
            out = K.copy()
            for (A, _), M in zip(T, Ms):
                AK = _mul(A, K)
                out -= g * (AK if M is None else AK @ M)
            return out
        if which == "L0":
            return Minv(R)
        return pcg(Aop, R, Minv)

    def solve_S(self, R, Xh, Yh, g, which="all"):
        T = self._terms(which)
        As = [None if A is None else Xh.T @ (A @ Xh) for A, _ in T]
        Bs = [None if B is None else Yh.T @ (B @ Yh) for _, B in T]
        lx, Px = np.linalg.eigh(As[0])
        ly, Py = np.linalg.eigh(Bs[1])

        def Minv(Rr):
            Rt = Px.T @ Rr @ Py
            Rt /= 1 - g * (lx[:, None] + ly[None, :])
            return Px @ Rt @ Py.T

        def Aop(S):
            out = S.copy()
            for A, B in zip(As, Bs):
                AS = S if A is None else A @ S
                out -= g * (AS if B is None else AS @ B)
            return out
        if which == "L0":
            return Minv(R)
        return pcg(Aop, R, Minv)

    def initial(self):
        x = self.x
        X, Y = np.meshgrid(x, x, indexing="ij")
        with np.errstate(all="ignore"):
            num = (np.exp(-np.tan(X) ** 2) + np.exp(-np.tan(Y) ** 2)) \
                * np.sin(X) * np.sin(Y)
            den = 1 + np.exp(np.abs(1 / np.sin(-X / 2))) \
                + np.exp(np.abs(1 / np.sin(-Y / 2)))
            A0 = num / den
        A0[~np.isfinite(A0)] = 0.0
        return A0


# ----------------------------------------------------------------------------
# low-rank IMEX-GC step (split=False: whole L implicit; True: L1 explicit)
# ----------------------------------------------------------------------------
def implicit_stage_vc(prob, W, g, aug_bases, tol, rmax, which, ext,
                      aug_tol=1e-12):
    Xw, Sw, Yw = W
    K = prob.solve_K(Xw @ Sw, Yw, g, "x", which)
    Lm = prob.solve_K(Yw @ Sw.T, Xw, g, "y", which)
    Xh = _reduced_basis(np.hstack([K, Xw] + [b[0] for b in aug_bases]), aug_tol)
    Yh = _reduced_basis(np.hstack([Lm, Yw] + [b[1] for b in aug_bases]), aug_tol)
    R = (Xh.T @ Xw) @ Sw @ (Yw.T @ Yh)
    Sh = prob.solve_S(R, Xh, Yh, g, which)
    U_, s, Vt = np.linalg.svd(Sh)
    r = truncate_svals(s, tol, rmax)
    ke = min(ext * r, s.size)
    return (Xh @ U_[:, :r], np.diag(s[:r]), Yh @ Vt[:r].T), \
        (Xh @ U_[:, :ke], Yh @ Vt[:ke].T)


def step_lowrank_vc(prob, U, dt, tab, tol, rmax=None, ext=2, E=None,
                    split=False, rtol_w=1e-12, aug="all"):
    """aug='all': RAIL augmentation [K, X_W, all previous stage bases];
       aug='lean': [K, X_W] only (W already contains U^n and stage terms)."""
    Ah, A, _ = tab
    s = A.shape[0]
    imp = "L0" if split else "all"

    def expl(V, Ev):
        t = N_oblique(prob, V, Ev if ext > 1 else None)
        if split:
            t = t + prob.L_terms(V, 1.0, "L1")
        return t
    stages, Nt, Lt = [U], [expl(U, E)], [prob.L_terms(U, 1.0, imp)]
    Ek = E
    for k in range(1, s):
        terms = [U]
        for j in range(k):
            if Ah[k, j] != 0:
                terms += [(a, dt * Ah[k, j] * c, b) for a, c, b in Nt[j]]
            if A[k, j] != 0:
                terms += [(a, dt * A[k, j] * c, b) for a, c, b in Lt[j]]
        W = compress(terms, 1e-2 * tol, rtol=rtol_w)
        Uk, Ek = implicit_stage_vc(prob, W, dt * A[k, k],
                                   [(u[0], u[2]) for u in stages]
                                   if aug == "all" else [],
                                   tol, rmax, imp, ext)
        stages.append(Uk)
        if k < s - 1:
            Nt.append(expl(Uk, Ek))
            Lt.append(prob.L_terms(Uk, 1.0, imp))
    return stages[-1], Ek


# ----------------------------------------------------------------------------
# full-rank steppers
# ----------------------------------------------------------------------------
def step_full_vc(prob, U, dt, tab, split=False):
    Ah, A, _ = tab
    s = A.shape[0]
    imp = "L0" if split else "all"
    G = (lambda V: prob.N_entries(V) + prob.L_full(V, "L1")) if split \
        else prob.N_entries
    stages, Gs, Ls = [U], [G(U)], [prob.L_full(U, imp)]
    for k in range(1, s):
        W = U.copy()
        for j in range(k):
            W += dt * (Ah[k, j] * Gs[j] + A[k, j] * Ls[j])
        Uk = prob.solve_full(W, dt * A[k, k], imp)
        stages.append(Uk)
        Gs.append(G(Uk))
        Ls.append(prob.L_full(Uk, imp))
    return stages[-1]


def _phi(z, k):
    """phi_1, phi_2 with series near 0."""
    out = np.empty_like(z)
    small = np.abs(z) < 1e-3
    zs, zb = z[small], z[~small]
    if k == 1:
        out[~small] = np.expm1(zb) / zb
        out[small] = 1 + zs / 2 + zs ** 2 / 6
    else:
        out[~small] = (np.expm1(zb) - zb) / zb ** 2
        out[small] = 0.5 + zs / 6 + zs ** 2 / 24
    return out


def step_etd(prob, U, dt, order=1):
    """Exponential integrators for L0 (exact via FFT), G = N + L1 explicit.
    order 1: exponential Euler; order 2: ETD2RK (Cox-Matthews).
    Full rank: an upper bound on what PERK(-DEIM) can achieve."""
    z = dt * (prob.lam[:, None] + prob.lam[None, :])
    E, P1, P2 = np.exp(z), _phi(z, 1), _phi(z, 2)
    G = lambda V: prob.N_entries(V) + prob.L_full(V, "L1")
    sym = lambda M, V: np.real(np.fft.ifft2(M * np.fft.fft2(V)))
    GU = G(U)
    a = sym(E, U) + dt * sym(P1, GU)
    if order == 1:
        return a
    return a + dt * sym(P2, G(a) - GU)


def integrate(stepper, U0, T, dt, lowrank=False, **kw):
    n = int(round(T / dt))
    U, E = U0, kw.pop("E", None)
    for _ in range(n):
        if lowrank:
            U, E = stepper(U=U, dt=dt, E=E, **kw)
        else:
            U = stepper(U=U, dt=dt, **kw)
        if not np.all(np.isfinite(U[0] if lowrank else U)):
            return None
        if (np.linalg.norm(to_full(U)) if lowrank else np.linalg.norm(U)) > 1e8:
            return None
    return U


# ----------------------------------------------------------------------------
class HighContrastAC(VarCoeffAllenCahn):
    """u_t = div(c grad u) + u - u^3,  c = kappa * exp(gamma s(x) s(y)).
    Contrast c_max/c_min = exp(2 gamma).  L = L0 + L1 with
    L0 = kappa c0 (D (x) I + I (x) D)   (constant coefficient: preconditioner,
                                         and the exponential/implicit part of
                                         split competitors),
    L1 = conservative FD of div((c - kappa c0) grad), written as a short sum of
         Kronecker terms via SVD of the face coefficients (rel. tol 1e-13)."""

    def __init__(self, n, kappa=0.01, gamma=2.0, c0=1.0, s=np.sin):
        self.n, self.kappa, self.gamma, self.c0 = n, kappa, gamma, c0
        h = 2 * np.pi / n
        self.h = h
        x = h * np.arange(n)
        self.x = x
        e = np.ones(n)
        Bf = sp.diags([-e, e[:-1]], [0, 1], shape=(n, n), format="lil")
        Bf[n - 1, 0] = 1.0
        Bf = (Bf / h).tocsr()
        D = -(Bf.T @ Bf)
        cfun = lambda X, Y: np.exp(gamma * s(X) * s(Y))
        xf = x + h / 2
        Cx = cfun(xf[:, None], x[None, :]) - c0      # x-faces (i+1/2, j)
        Cy = cfun(x[:, None], xf[None, :]) - c0      # y-faces (i, j+1/2)
        self.terms = [(kappa * c0 * D, None), (None, kappa * c0 * D)]
        G = lambda a: (-(Bf.T @ sp.diags(a) @ Bf)).tocsr()
        for C, xdir in [(Cx, True), (Cy, False)]:
            Uc, sc, Vct = np.linalg.svd(C)
            q = int(np.sum(sc > 1e-13 * sc[0]))
            for k in range(q):
                a = kappa * sc[k] * Uc[:, k]
                b = Vct[k]
                if xdir:
                    self.terms.append((G(a), sp.diags(b).tocsr()))
                else:
                    self.terms.append((sp.diags(a).tocsr(), G(b)))
        self.q = len(self.terms) - 2
        k = np.arange(n)
        self.lam = kappa * c0 * (2 * np.cos(2 * np.pi * k / n) - 2) / h ** 2
        self.nevals = 0
        c = cfun(x[:, None], x[None, :])
        self.cmin, self.cmax = c.min(), c.max()
