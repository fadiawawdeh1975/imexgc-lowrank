"""IMEX-GC: implicit-explicit dynamical low-rank integration with enlarged interpolation bases.

Modules
-------
core        IMEX-RK tableaux, low-rank utilities, QDEIM, the IMEX-GC step (separable stiff part)
allen_cahn  Allen-Cahn benchmark problem
varcoeff    non-separable stiff operators (variable / high-contrast diffusion), PCG solves, split/ETD baselines
bgk1d       BGK relaxation in 1d1v: full-rank IMEX and the conservative low-rank IMEX-GC variant
bgk2d       BGK relaxation in 2d2v (same interface as bgk1d)
buc         basis-update-and-collocate (BUC) integrator used for comparison
"""
__version__ = "1.0.0"
