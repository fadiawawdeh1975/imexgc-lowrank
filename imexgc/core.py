"""
IMEX-GC: low-rank IMEX Runge-Kutta integrator with
  * Galerkin (orthogonal) implicit treatment of the stiff Sylvester part
        L(U) = Ax U + U Ay^T          (RAIL-style K/L/S Sylvester solves)
  * Collocation (DEIM oblique projection) explicit treatment of the
    nonstiff nonlinearity N(U), evaluated entry-wise on r rows + r columns only.

Matrix ODE:  U' = Ax U + U Ay^T + N(U),   Ax, Ay symmetric.

Low-rank matrices are kept as factors (X, S, Y) with U = X S Y^T,
X, Y orthonormal.  A generic "term" is a triple (Lf, C, Rf) meaning Lf C Rf^T.
"""
import numpy as np
import scipy.linalg as sla

# ----------------------------------------------------------------------------
# IMEX-RK tableaux (explicit Ahat, implicit A); all are globally stiffly
# accurate (GSA): last rows equal the weights, so U^{n+1} = last stage.
# ----------------------------------------------------------------------------
def tableau(name):
    if name == "IMEX1":          # forward/backward Euler, order 1
        Ah = np.array([[0, 0], [1, 0.]])
        A = np.array([[0, 0], [0, 1.]])
        p = 1
    elif name == "ARS222":       # Ascher-Ruuth-Spiteri (2,2,2), order 2
        g = 1 - 1 / np.sqrt(2)
        d = 1 - 1 / (2 * g)
        Ah = np.array([[0, 0, 0], [g, 0, 0], [d, 1 - d, 0]])
        A = np.array([[0, 0, 0], [0, g, 0], [0, 1 - g, g]])
        p = 2
    elif name == "ARS443":       # Ascher-Ruuth-Spiteri (4,4,3), order 3
        Ah = np.array([[0, 0, 0, 0, 0],
                       [1/2, 0, 0, 0, 0],
                       [11/18, 1/18, 0, 0, 0],
                       [5/6, -5/6, 1/2, 0, 0],
                       [1/4, 7/4, 3/4, -7/4, 0]])
        A = np.array([[0, 0, 0, 0, 0],
                      [0, 1/2, 0, 0, 0],
                      [0, 1/6, 1/2, 0, 0],
                      [0, -1/2, 1/2, 1/2, 0],
                      [0, 3/2, -3/2, 1/2, 1/2]])
        p = 3
    else:
        raise ValueError(name)
    return Ah, A, p


# ----------------------------------------------------------------------------
# Low-rank utilities
# ----------------------------------------------------------------------------
def truncate_svals(s, tol, rmax=None, rmin=1):
    """number of singular values to keep: Frobenius tail <= tol (absolute)."""
    tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]  # tail[k] = ||s[k:]||
    keep = np.nonzero(tail > tol)[0]
    r = keep[-1] + 1 if keep.size else 0
    r = max(r, rmin)
    if rmax is not None:
        r = min(r, rmax)
    return min(r, s.size)


def compress(terms, tol, rmax=None, rtol=0.0):
    """Sum of terms Lf C Rf^T  ->  truncated (X, S, Y), S diagonal.
    Keeps Frobenius tail <= max(tol, rtol*||sum||)."""
    Lf = np.hstack([t[0] for t in terms])
    Rf = np.hstack([t[2] for t in terms])
    C = sla.block_diag(*[t[1] for t in terms])
    Qx, Rx = np.linalg.qr(Lf)
    Qy, Ry = np.linalg.qr(Rf)
    U_, s, Vt = np.linalg.svd(Rx @ C @ Ry.T)
    r = truncate_svals(s, max(tol, rtol * np.linalg.norm(s)), rmax)
    return Qx @ U_[:, :r], np.diag(s[:r]), Qy @ Vt[:r].T


def to_full(U):
    X, S, Y = U
    return X @ S @ Y.T


def qdeim(Q):
    """QDEIM indices for orthonormal Q (n x r) via column-pivoted QR of Q^T."""
    _, _, piv = sla.qr(Q.T, pivoting=True, mode="economic")
    return piv[: Q.shape[1]]


# ----------------------------------------------------------------------------
# Problem container
# ----------------------------------------------------------------------------
class SylvesterProblem:
    """U' = Ax U + U Ay^T + N(U); N acts entry-wise: N(U)_ij = f(U_ij, i, j)."""

    def __init__(self, Ax, Ay, f):
        assert np.allclose(Ax, Ax.T) and np.allclose(Ay, Ay.T)
        self.Ax, self.Ay, self.f = Ax, Ay, f
        self.lx, self.Qx = np.linalg.eigh(Ax)
        self.ly, self.Qy = np.linalg.eigh(Ay)
        self.nevals = 0          # number of scalar evaluations of f

    # -- nonlinearity on index sets (I rows, J cols); None = all ----------
    def N_entries(self, B, I=None, J=None):
        self.nevals += B.size
        return self.f(B, I, J)

    # -- hooks (override for fast structured operators) ----------------------
    def apply(self, B, side="x"):
        return (self.Ax if side == "x" else self.Ay) @ B

    def solve_shifted(self, B, mu, g, side="x"):
        """column j:  (I - g (A_side + mu_j I)) k_j = b_j"""
        lam, Q = (self.lx, self.Qx) if side == "x" else (self.ly, self.Qy)
        Bt = Q.T @ B
        Bt /= 1 - g * (lam[:, None] + mu[None, :])
        return Q @ Bt

    # -- linear part on a low-rank matrix, as terms --------------------------
    def L_terms(self, U, c):
        X, S, Y = U
        return [(self.apply(X, "x"), c * S, Y), (X, c * S, self.apply(Y, "y"))]

    # -- full-rank shifted Sylvester solve: U - g(Ax U + U Ay) = W ----------
    def solve_full(self, W, g):
        Wt = self.Qx.T @ W @ self.Qy
        Wt /= 1 - g * (self.lx[:, None] + self.ly[None, :])
        return self.Qx @ Wt @ self.Qy.T

    # -- K-step: K - g(Ax K + K M) = B, with M = Y0^T Ay Y0 (r x r sym) ----
    def solve_K(self, B, M, g, side="x"):
        mu, P = np.linalg.eigh(M)
        return self.solve_shifted(B @ P, mu, g, side) @ P.T


# ----------------------------------------------------------------------------
# Explicit-term projections
# ----------------------------------------------------------------------------
def N_oblique(prob, U, ext=None):
    """DEIM (interpolatory) tangent-space projection of N(U), as terms.
    P[Z] = X X_I^{-1} Z_I + Z_J Y_J^{-T} Y^T - X X_I^{-1} Z_IJ Y_J^{-T} Y^T
    Only rows I and columns J of N(U) are evaluated.
    If ext=(Xe, Ye) is given, the interpolation (index selection and tangent
    space) uses the enlarged orthonormal bases Xe ⊇ X, Ye ⊇ Y instead."""
    X, S, Y = U
    XS = X @ S
    if ext is not None:
        X, Y = ext
    I, J = qdeim(X), qdeim(Y)
    Yu = U[2]
    ZI = prob.N_entries(XS[I] @ Yu.T, I, None)     # kx x n
    ZJ = prob.N_entries(XS @ Yu[J].T, None, J)     # m x ky
    ZIJ = ZI[:, J]
    Ainv = np.linalg.inv(X[I])                     # X_I^{-1}
    Binv = np.linalg.inv(Y[J]).T                   # Y_J^{-T}
    return [(X, np.eye(X.shape[1]), (Ainv @ ZI).T),
            (ZJ @ Binv, np.eye(Y.shape[1]), Y),
            (X, -Ainv @ ZIJ @ Binv, Y)]


def N_orthogonal(prob, U):
    """Orthogonal tangent-space projection of N(U): needs the full m x n N(U)."""
    X, S, Y = U
    Z = prob.N_entries(X @ S @ Y.T)
    r = X.shape[1]
    Ir = np.eye(r)
    ZY = Z @ Y
    return [(X, Ir, Z.T @ X), (ZY, Ir, Y), (X, -X.T @ ZY, Y)]


# ----------------------------------------------------------------------------
# Implicit Galerkin stage solve (RAIL reduced augmentation)
#    find U ~ (I - g L)^{-1} W  with W = (Xw, Sw, Yw)
# ----------------------------------------------------------------------------
def implicit_stage(prob, W, g, aug_bases, tol, rmax, aug_tol=1e-12, ext=1):
    Xw, Sw, Yw = W
    # K and L steps with predicted bases X0 = Xw, Y0 = Yw
    My = Yw.T @ prob.apply(Yw, "y")
    Mx = Xw.T @ prob.apply(Xw, "x")
    K = prob.solve_K(Xw @ Sw, My, g, "x")          # m x rw
    Lm = prob.solve_K(Yw @ Sw.T, Mx, g, "y")       # n x rw
    # reduced augmentation: K, current W basis, previous-stage bases
    Xa = np.hstack([K, Xw] + [b[0] for b in aug_bases])
    Ya = np.hstack([Lm, Yw] + [b[1] for b in aug_bases])
    Xh = _reduced_basis(Xa, aug_tol)
    Yh = _reduced_basis(Ya, aug_tol)
    STATS["rank_aug"].append(max(Xh.shape[1], Yh.shape[1]))
    # Galerkin S-step:  S - g (Xh^T Ax Xh S + S Yh^T Ay Yh) = Xh^T W Yh
    Ax_h = Xh.T @ prob.apply(Xh, "x")
    Ay_h = Yh.T @ prob.apply(Yh, "y")
    lx, Px = np.linalg.eigh(Ax_h)
    ly, Py = np.linalg.eigh(Ay_h)
    rhs = Px.T @ ((Xh.T @ Xw) @ Sw @ (Yw.T @ Yh)) @ Py
    rhs /= 1 - g * (lx[:, None] + ly[None, :])
    Sh = Px @ rhs @ Py.T
    # final truncation
    U_, s, Vt = np.linalg.svd(Sh)
    r = truncate_svals(s, tol, rmax)
    ke = min(ext * r, s.size)
    E = (Xh @ U_[:, :ke], Yh @ Vt[:ke].T)
    return (Xh @ U_[:, :r], np.diag(s[:r]), Yh @ Vt[:r].T), E


def _reduced_basis(M, tol):
    Q, R = np.linalg.qr(M)
    U_, s, _ = np.linalg.svd(R)
    k = max(1, int(np.sum(s > tol * s[0])))
    return Q @ U_[:, :k]


# ----------------------------------------------------------------------------
# Time steppers
# ----------------------------------------------------------------------------
STATS = {"rank_W": [], "rank_aug": []}


def step_lowrank(prob, U, dt, tab, tol, rmax=None, proj="deim", ext=1,
                 E=None, rtol_w=1e-12):
    """One IMEX-GC step. U=(X,S,Y). E = enlarged interpolation basis of U
    (or None). Returns (U_new, E_new)."""
    Ah, A, _ = tab
    s = A.shape[0]
    def Nproj(V, Ev):
        if proj == "deim":
            return N_oblique(prob, V, Ev if ext > 1 else None)
        return N_orthogonal(prob, V)
    stages, Nt, Lt = [U], [], []
    Nt.append(Nproj(U, E) if np.any(Ah[1:, 0]) else None)
    Lt.append(prob.L_terms(U, 1.0) if np.any(A[1:, 0]) else None)
    Ek = E
    for k in range(1, s):
        terms = [U]
        for j in range(k):
            if Ah[k, j] != 0:
                terms += [(a, dt * Ah[k, j] * c, b) for a, c, b in Nt[j]]
            if A[k, j] != 0:
                terms += [(a, dt * A[k, j] * c, b) for a, c, b in Lt[j]]
        W = compress(terms, 1e-2 * tol, rtol=rtol_w)   # tighter tol on RHS
        STATS["rank_W"].append(W[0].shape[1])
        g = dt * A[k, k]
        Uk, Ek = implicit_stage(prob, W, g, [(u[0], u[2]) for u in stages],
                                tol, rmax, ext=ext)
        stages.append(Uk)
        need_N = k < s - 1 and np.any(Ah[k + 1:, k])
        need_L = k < s - 1 and np.any(A[k + 1:, k])
        Nt.append(Nproj(Uk, Ek) if need_N else None)
        Lt.append(prob.L_terms(Uk, 1.0) if need_L else None)
    return stages[-1], Ek                          # GSA


def step_full(prob, U, dt, tab):
    Ah, A, _ = tab
    s = A.shape[0]
    Ax, Ay = prob.Ax, prob.Ay
    stages = [U]
    Ns = [prob.N_entries(U)]
    Ls = [Ax @ U + U @ Ay]
    for k in range(1, s):
        W = U.copy()
        for j in range(k):
            W += dt * (Ah[k, j] * Ns[j] + A[k, j] * Ls[j])
        Uk = prob.solve_full(W, dt * A[k, k]) if A[k, k] != 0 else W
        stages.append(Uk)
        Ns.append(prob.N_entries(Uk))
        Ls.append(Ax @ Uk + Uk @ Ay)
    return stages[-1]


def integrate(stepper, U0, T, dt, callback=None, **kw):
    n = int(round(T / dt))
    U = U0
    lowrank = stepper is step_lowrank
    E = kw.pop("E", None)
    for i in range(n):
        if lowrank:
            U, E = stepper(U=U, dt=dt, E=E, **kw)
        else:
            U = stepper(U=U, dt=dt, **kw)
        if callback is not None:
            callback((i + 1) * dt, U)
    return U
