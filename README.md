# IMEX-GC: enlarged interpolation bases for implicit–explicit dynamical low-rank integration

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24867020.svg)](https://doi.org/10.5281/zenodo.24867020)

Python reference implementation and reproducibility package for the paper

> F. Awawdeh, *Enlarged interpolation bases for implicit–explicit dynamical low-rank integration of
> stiff nonlinear and kinetic equations*, preprint, 2026.

IMEX-GC integrates stiff nonlinear matrix differential equations

$$ \dot U = \mathcal{L}(U) + N(U), \qquad U(t)\in\mathbb{R}^{m\times n}, $$

in low-rank form. The stiff operator $\mathcal{L}$ is treated **implicitly** by augmented Galerkin stages;
the nonlinearity $N$ is treated **explicitly** by discrete empirical interpolation (DEIM), so only
$\mathcal{O}((m+n)r)$ entries of $N$ are evaluated per stage. Interpolating on the rank-$r$ factors
leaves an error inside the tangent space that truncation cannot remove (a rank-independent error
floor). IMEX-GC instead interpolates on an **enlarged $2r$-dimensional basis** taken from the leading
singular directions of the untruncated implicit stage, which recovers the accuracy and temporal order
of orthogonal projection at interpolatory cost.

The package also contains
* non-separable stiff operators $\mathcal{L}(U)=\sum_q A_q U B_q^\top$ (variable and high-contrast
  diffusion), solved by preconditioned conjugate gradients, with split IMEX and ETD2RK baselines;
* a conservative, asymptotic-preserving variant for the nonlinear BGK equation in 1d1v and 2d2v
  (interpolated Maxwellian, moment-consistent discrete Maxwellian, LoMaC-type conservative truncation);
* an implementation of the basis-update-and-collocate (BUC) integrator used for comparison.

## Installation

```bash
git clone https://github.com/fadiawawdeh1975/imexgc-lowrank.git
cd imexgc-lowrank
python -m pip install -r requirements.txt     # numpy, scipy, matplotlib
python -m pip install -e .                    # optional: makes `import imexgc` available everywhere
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11. All scripts also run without
installation from the repository root.

## Quick start

```bash
python examples/quickstart.py      # Allen–Cahn, n = 256: plain DEIM vs IMEX-GC vs orthogonal (a few seconds)
python -m pytest -q tests          # smoke tests (about a second)
```

```python
from imexgc.core import tableau, integrate, step_lowrank
from imexgc.allen_cahn import AllenCahn
P = AllenCahn(256); tab = tableau("ARS443")          # IMEX1, ARS222 or ARS443
U = integrate(step_lowrank, U0, T, dt, prob=P, tab=tab,
              tol=tol, proj="deim", ext=2, E=E0)      # ext=2: enlarged interpolation basis
```
`U` is returned as factors `(X, S, Y)` with `U ≈ X @ S @ Y.T`; see `examples/quickstart.py` for a complete script.

## Repository layout

```
imexgc/                 the method
  core.py               IMEX-RK tableaux, compression/truncation, QDEIM, IMEX-GC step (separable L)
  allen_cahn.py         Allen–Cahn benchmark (FFT / stencil operators)
  varcoeff.py           non-separable L, PCG solver, high-contrast problem, split IMEX and ETD baselines
  bgk1d.py              BGK 1d1v: full-rank IMEX and the conservative low-rank IMEX-GC variant
  bgk2d.py              BGK 2d2v (same interface as bgk1d)
  buc.py                basis-update-and-collocate (BUC) integrator
experiments/            one script per experiment of the paper (writes into results/)
results/                the raw results (JSON / logs / snapshots) used in the paper
scripts/make_tables.py  regenerates every LaTeX table of the paper from results/  -> tables/
scripts/make_figures.py regenerates every figure of the paper from results/      -> figures/
examples/quickstart.py  minimal example
tests/                  smoke tests
run_all.sh              re-runs every experiment, then tables and figures
```

## Reproducing the paper

The stored results reproduce all tables and figures without re-running anything:

```bash
python scripts/make_tables.py      # -> tables/*.tex  (identical to the tables in the paper)
python scripts/make_figures.py     # -> figures/*.pdf
```

To recompute a result, run the corresponding script from `experiments/` (see the usage line at the
top of each file), or `./run_all.sh` for everything.

| Paper | Script(s) | Result file(s) |
|---|---|---|
| §5.1, Table 1 (plain vs enlarged DEIM vs orthogonal, n = 1024) | `ac_compare_projections.py 1024 10 1e-12` | `run1024.log` |
| §5.1, Table 2 (convergence orders) | `ac_order.py` | `order.json` |
| §5.1, Fig. 1 (run time vs n) | `ac_scaling.py` | `scaling.json`, `scaling.log` |
| §5.2, Fig. 2 (non-separable L vs splitting) | `vc_sweep.py 0.5 0.9`, `hc_sweep.py 1.5`, `hc_sweep.py 2.5` | `vc_sweep_0.5_0.9.json`, `hc_sweep_*.json` |
| §5.3, Table 3 (high-contrast cost) | `hc_scaling.py <n> [full_steps]` | `hc_scaling_<n>.json` |
| §5.4, Tables 4–5 (BGK 1d1v) | `bgk1d_sweep.py`, `bgk1d_order.py` | `bgk_sweep.json`, `bgk_order.json` |
| §5.5, Tables 6–8, Fig. 3 (BGK 2d2v) | `bgk2d_sweep.py`, `bgk2d_scaling.py`, `bgk2d_order.py`, `bgk2d_order_cases.py`, `bgk2d_long.py` | `bgk2d_*.json`, `bgk2d_long_rho_*.npy` |
| §5.6, Table 9, Fig. 4 (BUC comparison) | `buc_sweep.py`, `buc_eps1e-6.py` | `buc_sweep_*.json` |

`hc_scaling.py`, `hc_augmentation.py` and `hc_plateau.py` also contain the supporting runs quoted in the
text of §5.3.

**Run times.** The numbers in the paper were obtained with NumPy on a 2-core machine; absolute
times depend on hardware and BLAS, only relative comparisons are meaningful. Most scripts finish in
minutes. The expensive ones are `ac_compare_projections.py` (full-rank reference at n = 1024),
`hc_scaling.py 1024/2048`, the 2d2v long-time runs and the BUC sweeps at small ε (hours each). For the
largest cases the full-rank cost is extrapolated from a few steps, as stated in the paper.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`) and the software archive:
F. Awawdeh, *IMEX-GC: code and data*, Zenodo, 2026, https://doi.org/10.5281/zenodo.24867020
(version 1.0.0, used in the paper: https://doi.org/10.5281/zenodo.24867021).

## License

MIT, see `LICENSE`.
