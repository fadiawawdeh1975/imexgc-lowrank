"""
2d2v BGK:  f_t + v . grad_x f = (M[f] - f)/eps on [0,2pi)^2 x [-Lv,Lv]^2.
x | v separation: f is an (nx^2) x (nv^2) matrix (row index i1*nx+i2, column j1*nv+j2),
as in Dektor & Einkemmer (2025).  Same interface as bgk1d.BGK1D, so bgk1d.step_full and
bgk1d.step_lowrank are reused unchanged (moments: rho, j1, j2, E; rank-4 correction).
"""
import numpy as np


class BGK2D:
    def __init__(self, nx=32, nv=32, Lv=8.0, eps=1.0, cons_M=False):
        """cons_M: correct the discrete Maxwellian by a rank-4 term so that its
        discrete moments equal the target moments exactly (separable 1D sums,
        so only the sampled entries of M are ever formed)."""
        self.nx, self.nvd, self.eps, self.cons_M = nx, nv, eps, cons_M
        self.Nx, self.nv = nx * nx, nv * nv
        x = 2 * np.pi * np.arange(nx) / nx
        X1, X2 = np.meshgrid(x, x, indexing="ij")
        self.x1, self.x2 = X1.ravel(), X2.ravel()
        dv = 2 * Lv / nv
        v = -Lv + dv * (np.arange(nv) + 0.5)
        self.v1d, self.dv = v, dv
        V1, V2 = np.meshgrid(v, v, indexing="ij")
        self.v1, self.v2 = V1.ravel(), V2.ravel()
        self.w = dv ** 2 * np.ones(self.nv)
        k = np.fft.fftfreq(nx, 1.0 / nx)
        k[nx // 2] = 0.0
        self.ik = 1j * k
        v1, v2 = self.v1, self.v2
        vv = v1 ** 2 + v2 ** 2
        self.Qm = np.stack([np.ones(self.nv), v1, v2, 0.5 * vv], 1) * self.w[:, None]
        wgt = np.exp(-vv / 2) / (2 * np.pi)
        self.Phi = np.stack([wgt, wgt * v1, wgt * v2, wgt * vv], 1)
        self.Ginv = np.linalg.inv(self.Qm.T @ self.Phi)
        self.nevals = 0

    # ---- spatial derivatives on the row (x) index --------------------------
    def _D(self, A, axis):
        nx = self.nx
        B = A.reshape(nx, nx, -1)
        shape = [1, 1, 1]
        shape[axis] = nx
        Bh = np.fft.fft(B, axis=axis) * self.ik.reshape(shape)
        return np.real(np.fft.ifft(Bh, axis=axis)).reshape(A.shape)

    def T_full(self, F):
        return -self._D(F, 0) * self.v1[None, :] - self._D(F, 1) * self.v2[None, :]

    def T_terms(self, U, c=1.0):
        X, S, Y = U
        return [(-self._D(X, 0), c * S, self.v1[:, None] * Y),
                (-self._D(X, 1), c * S, self.v2[:, None] * Y)]

    # ---- moments / Maxwellian ----------------------------------------------
    def moments_full(self, F):
        return F @ self.Qm

    def moments_terms(self, terms):
        return sum(L @ (C @ (R.T @ self.Qm)) for L, C, R in terms)

    def maxwellian(self, m, I=None, J=None):
        if I is not None:
            m = m[I]
        rho = m[:, 0]
        u1, u2 = m[:, 1] / rho, m[:, 2] / rho
        T = (2 * m[:, 3] / rho - u1 ** 2 - u2 ** 2) / 2
        v1 = self.v1 if J is None else self.v1[J]
        v2 = self.v2 if J is None else self.v2[J]
        M = (rho / (2 * np.pi * T))[:, None] * np.exp(
            -((v1[None, :] - u1[:, None]) ** 2 + (v2[None, :] - u2[:, None]) ** 2)
            / (2 * T[:, None]))
        self.nevals += M.size
        if self.cons_M:
            # discrete moments of M per row via separable 1D sums (O(rows * nv))
            vd, dv = self.v1d, self.dv
            def sums(u):
                g = np.exp(-(vd[None, :] - u[:, None]) ** 2 / (2 * T[:, None])) * dv
                return g.sum(1), g @ vd, g @ vd ** 2
            a0, a1, a2 = sums(u1)
            b0, b1, b2 = sums(u2)
            c = rho / (2 * np.pi * T)
            mM = np.stack([c * a0 * b0, c * a1 * b0, c * a0 * b1,
                           0.5 * c * (a2 * b0 + a0 * b2)], 1)
            Acor = (m - mM) @ self.Ginv.T
            Phi = self.Phi if J is None else self.Phi[J]
            M = M + Acor @ Phi.T
        return M

    def initial(self):
        x1, x2 = self.x1, self.x2
        rho = 1 + 0.3 * np.sin(x1) * np.cos(x2)
        u1, u2 = 0.2 * np.sin(x2), -0.2 * np.sin(x1)
        T = 1 + 0.2 * np.cos(x1 + x2)
        def M(a1):
            return (rho / (2 * np.pi * T))[:, None] * np.exp(
                -((self.v1[None, :] - a1[:, None]) ** 2
                  + (self.v2[None, :] - u2[:, None]) ** 2) / (2 * T[:, None]))
        return 0.5 * (M(u1 + 0.8) + M(u1 - 0.8))     # non-equilibrium (two beams)
