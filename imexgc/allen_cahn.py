"""Allen-Cahn benchmark of Carrel-Kressner-Lam-Vandereycken (2025), Sec. 4.4:
   A' = D A + A D + A - A.^3 on [0,2pi]^2 periodic, D = kappa * 1D FD Laplacian."""
import numpy as np
from .core import SylvesterProblem


class AllenCahn(SylvesterProblem):
    def __init__(self, n, kappa=0.01):
        h = 2 * np.pi / n
        self.n, self.kappa, self.h = n, kappa, h
        D = (np.diag(-2 * np.ones(n)) + np.diag(np.ones(n - 1), 1)
             + np.diag(np.ones(n - 1), -1))
        D[0, -1] = D[-1, 0] = 1
        D *= kappa / h ** 2
        super().__init__(D, D, lambda B, I, J: B - B ** 3)
        k = np.arange(n)
        self.lam_fft = kappa * (2 * np.cos(2 * np.pi * k / n) - 2) / h ** 2

    # fast structured operators for the low-rank solver
    def apply(self, B, side="x"):
        c = self.kappa / self.h ** 2
        return c * (np.roll(B, 1, 0) + np.roll(B, -1, 0) - 2 * B)

    def solve_shifted(self, B, mu, g, side="x"):
        Bh = np.fft.fft(B, axis=0)
        Bh /= 1 - g * (self.lam_fft[:, None] + mu[None, :])
        return np.real(np.fft.ifft(Bh, axis=0))

    # fast full-rank operations (circulant D) for the reference solver
    def solve_full(self, W, g):
        Wh = np.fft.fft2(W)
        Wh /= 1 - g * (self.lam_fft[:, None] + self.lam_fft[None, :])
        return np.real(np.fft.ifft2(Wh))

    def L_full(self, U):
        c = self.kappa / self.h ** 2
        return c * (np.roll(U, 1, 0) + np.roll(U, -1, 0) + np.roll(U, 1, 1)
                    + np.roll(U, -1, 1) - 4 * U)

    def initial(self):
        x = 2 * np.pi * np.arange(self.n) / self.n
        X, Y = np.meshgrid(x, x, indexing="ij")
        with np.errstate(all="ignore"):
            num = (np.exp(-np.tan(X) ** 2) + np.exp(-np.tan(Y) ** 2)) \
                * np.sin(X) * np.sin(Y)
            den = 1 + np.exp(np.abs(1 / np.sin(-X / 2))) \
                + np.exp(np.abs(1 / np.sin(-Y / 2)))
            A0 = num / den
        A0[~np.isfinite(A0)] = 0.0
        return A0


def step_full_fast(prob, U, dt, tab):
    Ah, A, _ = tab
    s = A.shape[0]
    stages, Ns, Ls = [U], [prob.N_entries(U)], [prob.L_full(U)]
    for k in range(1, s):
        W = U.copy()
        for j in range(k):
            W += dt * (Ah[k, j] * Ns[j] + A[k, j] * Ls[j])
        Uk = prob.solve_full(W, dt * A[k, k]) if A[k, k] != 0 else W
        stages.append(Uk)
        Ns.append(prob.N_entries(Uk))
        Ls.append(prob.L_full(Uk))
    return stages[-1]
