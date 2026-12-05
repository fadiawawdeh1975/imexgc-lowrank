"""
1d1v BGK:  f_t + v f_x = (M[f] - f)/eps,  x in [0,2pi) periodic (Fourier), v in [-Lv,Lv].
f is an (nx x nv) matrix.  Transport T(f) = -Dx f diag(v) (explicit),
collision Q(f) = (M[f]-f)/eps (implicit, IMEX-RK ARS443, GSA => AP).

Implicit stage trick: Q conserves (rho, rho u, E), so the stage moments equal those
of the right-hand side W, M^(k) = M[m(W)] is known, and
        f^(k) = (W + c M^(k)) / (1 + c),   c = dt a_kk / eps.

Low-rank IMEX-GC version:
  * transport applied exactly to factors,
  * M^(k) (not low-rank) replaced by its DEIM interpolatory tangent-space projection
    built on the (tight-tolerance) basis of W  -> only |I| rows and |J| columns of M,
  * truncation, then a rank-3 conservative correction  f += A(x) Phi(v)^T  that restores
    the exact moments m(W) (computed from the uncompressed terms).
"""
import numpy as np
from .core import compress, qdeim, tableau, truncate_svals, to_full


class BGK1D:
    def __init__(self, nx=64, nv=128, Lv=10.0, eps=1.0):
        self.nx, self.nv, self.eps = nx, nv, eps
        self.x = 2 * np.pi * np.arange(nx) / nx
        dv = 2 * Lv / nv
        self.v = -Lv + dv * (np.arange(nv) + 0.5)
        self.w = dv * np.ones(nv)
        k = np.fft.fftfreq(nx, 1.0 / nx)
        k[nx // 2] = 0.0                                # odd derivative: kill Nyquist
        self.ik = 1j * k
        # moment test functions q = (1, v, v^2/2) and correction basis Phi
        v = self.v
        self.Qm = np.stack([np.ones(nv), v, 0.5 * v ** 2], 1) * self.w[:, None]
        wgt = np.exp(-v ** 2 / 2) / np.sqrt(2 * np.pi)
        self.Phi = np.stack([wgt, wgt * v, wgt * v ** 2], 1)      # nv x 3
        self.Ginv = np.linalg.inv(self.Qm.T @ self.Phi)            # 3 x 3
        self.nevals = 0

    # ---- operators --------------------------------------------------------
    def Dx(self, A):
        return np.real(np.fft.ifft(self.ik[:, None] * np.fft.fft(A, axis=0), axis=0))

    def T_full(self, F):
        return -self.Dx(F) * self.v[None, :]

    def T_terms(self, U, c=1.0):
        X, S, Y = U
        return [(-self.Dx(X), c * S, self.v[:, None] * Y)]

    def moments_full(self, F):
        return F @ self.Qm                                  # nx x 3

    def moments_terms(self, terms):
        return sum(L @ (C @ (R.T @ self.Qm)) for L, C, R in terms)

    def maxwellian(self, m, I=None, J=None):
        """M from moments m (nx x 3); rows I (x-indices) / columns J (v-indices)."""
        if I is not None:
            m = m[I]
        rho, j, E = m[:, 0], m[:, 1], m[:, 2]
        u = j / rho
        T = 2 * E / rho - u ** 2
        v = self.v if J is None else self.v[J]
        M = rho[:, None] / np.sqrt(2 * np.pi * T[:, None]) * \
            np.exp(-(v[None, :] - u[:, None]) ** 2 / (2 * T[:, None]))
        self.nevals += M.size
        return M

    def initial(self):
        x = self.x
        rho = 1 + 0.3 * np.sin(x)
        u = 0.2 * np.sin(x)
        T = 1 + 0.3 * np.cos(x)
        def M(uu):
            return rho[:, None] / np.sqrt(2 * np.pi * T[:, None]) * \
                np.exp(-(self.v[None, :] - uu[:, None]) ** 2 / (2 * T[:, None]))
        return 0.5 * (M(u + 0.8) + M(u - 0.8))       # non-equilibrium data


# ----------------------------------------------------------------------------
def step_full(P, F, dt, tab, explicit=False):
    """Full-rank IMEX ARS (or fully explicit RK with tableau Ah if explicit=True)."""
    Ah, A, _ = tab
    s = A.shape[0]
    Ts, Qs = [P.T_full(F)], [None]
    if explicit:
        Qs[0] = (P.maxwellian(P.moments_full(F)) - F) / P.eps
    for k in range(1, s):
        W = F.copy()
        for j in range(k):
            W += dt * Ah[k, j] * Ts[j]
            if explicit:
                W += dt * Ah[k, j] * Qs[j]
            elif A[k, j] != 0:
                W += dt * A[k, j] * Qs[j]
        if explicit:
            Fk = W
            Qs.append((P.maxwellian(P.moments_full(Fk)) - Fk) / P.eps)
        else:
            c = dt * A[k, k] / P.eps
            Fk = (W + c * P.maxwellian(P.moments_full(W))) / (1 + c)
            Qs.append((Fk - W) / (dt * A[k, k]))
        Ts.append(P.T_full(Fk))
    return Fk


def oblique_terms(P, m, X, Y):
    """DEIM tangent-space projection of M[m] on bases X (x), Y (v)."""
    I, J = qdeim(X), qdeim(Y)
    MI = P.maxwellian(m, I=I)               # |I| x nv
    MJ = P.maxwellian(m, J=J)               # nx x |J|
    MIJ = MI[:, J]
    Ainv = np.linalg.inv(X[I])
    Binv = np.linalg.inv(Y[J]).T
    return [(X, np.eye(X.shape[1]), (Ainv @ MI).T),
            (MJ @ Binv, np.eye(Y.shape[1]), Y),
            (X, -Ainv @ MIJ @ Binv, Y)]


STATS = {"rank": [], "rankW": []}


def orth_terms(P, m, X, Y):
    """orthogonal tangent-space projection of the FULL M[m] (needs all nx*nv entries)."""
    M = P.maxwellian(m)
    Ir = np.eye(X.shape[1])
    MY = M @ Y
    return [(X, Ir, M.T @ X), (MY, np.eye(Y.shape[1]), Y), (X, -X.T @ MY, Y)]


def step_lowrank(P, U, dt, tab, tol, rmax=None, conserve=True, interp="W"):
    """interp: 'W'     DEIM on the tight-tolerance basis of W (enlarged basis),
               'plain' DEIM on the leading rank(U^n) vectors of W,
               'orth'  orthogonal projection of the full Maxwellian on W's basis."""
    Ah, A, _ = tab
    s = A.shape[0]
    Ts, Qs = [P.T_terms(U)], [None]
    Uk = U
    for k in range(1, s):
        terms = [U]
        for j in range(k):
            terms += [(a, dt * Ah[k, j] * c, b) for a, c, b in Ts[j]]
            if A[k, j] != 0:
                terms += [(a, dt * A[k, j] * c, b) for a, c, b in Qs[j]]
        mW = P.moments_terms(terms)                      # exact target moments
        W = compress(terms, 1e-2 * tol, rtol=1e-12)
        STATS["rankW"].append(W[0].shape[1])
        Xi, Yi = W[0], W[2]
        if interp == "plain":
            r = U[0].shape[1]
            Xi, Yi = Xi[:, :r], Yi[:, :r]
        c = dt * A[k, k] / P.eps
        Mt = orth_terms(P, mW, Xi, Yi) if interp == "orth" else \
            oblique_terms(P, mW, Xi, Yi)
        Ft = [(W[0], W[1] / (1 + c), W[2])] + \
             [(a, cc * c / (1 + c), b) for a, cc, b in Mt]
        if conserve == "lomac":
            # LoMaC-type: split off the moment-carrying part with the projector
            # Pc(g) = m(g) Ginv^T Phi^T, truncate only the moment-free remainder,
            # then put back the exact target moments m(W).
            mF = P.moments_terms(Ft)
            Rem = compress(Ft + [(-(mF @ P.Ginv.T), np.eye(P.Phi.shape[1]), P.Phi)], tol, rmax)
            Uk = compress([Rem, ((mW - P.moments_terms([Rem])) @ P.Ginv.T,
                                 np.eye(P.Phi.shape[1]), P.Phi)], 0.0)
        else:
            Uk = compress(Ft, tol, rmax)
        if conserve is True:
            dm = mW - P.moments_terms([Uk])              # nx x 3
            Acor = dm @ P.Ginv.T                         # nx x 3
            Uk = compress([Uk, (Acor, np.eye(P.Phi.shape[1]), P.Phi)], 0.0)
        STATS["rank"].append(Uk[0].shape[1])
        g = 1.0 / (dt * A[k, k])
        # Q_k = (f^(k) - W) / (dt a_kk), stored in factored form
        Qs.append([compress([(Uk[0], g * Uk[1], Uk[2]),
                             (W[0], -g * W[1], W[2])], 1e-2 * tol * g,
                            rtol=1e-12)])
        Ts.append(P.T_terms(Uk))
    return Uk
