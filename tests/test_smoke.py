"""Fast smoke tests (about a minute in total). Run with:  python -m pytest -q tests"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from imexgc.core import tableau, integrate, step_lowrank, truncate_svals, to_full, compress
from imexgc.allen_cahn import AllenCahn, step_full_fast
from imexgc import bgk1d as B, buc


def _allen_cahn_errors(n=64, T=0.2, dt=0.02):
    P = AllenCahn(n); A0 = P.initial(); tab = tableau("ARS222")
    Uf = integrate(step_full_fast, A0, T, dt, prob=P, tab=tab); nr = np.linalg.norm(Uf)
    Xa, sa, Ya = np.linalg.svd(A0); tol = 1e-8 * nr; out = {}
    for name, proj, ext in [("deim1", "deim", 1), ("deim2", "deim", 2), ("orth", "orth", 1)]:
        r0 = truncate_svals(sa, tol)
        U0 = (Xa[:, :r0], np.diag(sa[:r0]), Ya[:r0].T); E0 = (Xa[:, :ext * r0], Ya[:ext * r0].T)
        U = integrate(step_lowrank, U0, T, dt, prob=P, tab=tab, tol=tol, proj=proj, ext=ext, E=E0)
        out[name] = np.linalg.norm(to_full(U) - Uf) / nr
    return out


def test_enlarged_deim_matches_orthogonal():
    e = _allen_cahn_errors()
    assert e["orth"] < 1e-5
    assert e["deim2"] < 10 * e["orth"] + 1e-6


def test_bgk1d_lowrank_conserves_moments():
    tab = tableau("ARS443"); dt = 0.005
    P = B.BGK1D(nx=32, nv=64, eps=1e-6); F0 = P.initial()
    tol = 1e-6 * np.linalg.norm(F0); U = compress([(F0, np.eye(P.nv), np.eye(P.nv))], tol)
    F = F0.copy()
    for _ in range(20):
        U = B.step_lowrank(P, U, dt, tab, tol, conserve="lomac"); F = B.step_full(P, F, dt, tab)
    m0 = P.moments_full(F0).sum(0); m1 = P.moments_full(to_full(U)).sum(0)
    drift = np.max(np.abs(m1 - m0)) / np.max(np.abs(m0))
    err = np.linalg.norm(to_full(U) - F) / np.linalg.norm(F)
    assert drift < 1e-6 and err < 1e-3


def test_buc_interpolated_entries_are_exact():
    P = B.BGK1D(nx=32, nv=64, eps=1e-2); F0 = P.initial()
    U = compress([(F0, np.eye(P.nv), np.eye(P.nv))], 1e-6 * np.linalg.norm(F0)); X, S, Y = U; Ff = to_full(U)
    H = P.T_full(Ff) + (P.maxwellian(P.moments_full(Ff)) - Ff) / P.eps
    I = np.array([3, 10, 20]); J = np.array([5, 30, 50]); s = np.abs(H).max()
    assert np.abs(buc.h_cols(P, X, S, Y, J) - H[:, J]).max() < 1e-10 * s
    assert np.abs(buc.h_rows(P, X, S, Y, I) - H[I]).max() < 1e-10 * s
