#!/usr/bin/env bash
# Re-run every experiment of the paper, then rebuild tables and figures.
# WARNING: the full set takes many hours on a laptop (see README for per-script run times).
# Results overwrite the files in results/. Run individual lines to reproduce single tables.
set -euo pipefail
cd "$(dirname "$0")/experiments"
R=../results

# Sec. 5.1  Allen-Cahn
python ac_order.py                        | tee $R/order.log
python ac_scaling.py                      > $R/scaling.log
python ac_compare_projections.py 1024 10 1e-12 > $R/run1024.log

# Sec. 5.2-5.3  non-separable and high-contrast diffusion
python vc_sweep.py 0.5 0.9                | tee $R/vc_sweep.log
python hc_sweep.py 1.5
python hc_sweep.py 2.5
for n in 256 512 1024; do python hc_scaling.py $n; done
python hc_scaling.py 2048 4               # full rank extrapolated from 4 steps

# Sec. 5.4  BGK 1d1v
python bgk1d_sweep.py                     | tee $R/bgk_sweep.log
python bgk1d_order.py                     | tee $R/bgk_order.log

# Sec. 5.5  BGK 2d2v
python bgk2d_sweep.py 1.0 1e-2
python bgk2d_sweep.py 1e-4 1e-6
python bgk2d_scaling.py
python bgk2d_order.py
for c in wp wp_c tight tight_c ip_c; do python bgk2d_order_cases.py $c; done
python bgk2d_long.py 1.0 5
python bgk2d_long.py 1e-2 10
python bgk2d_long.py 1e-6 10

# Sec. 5.6  comparison with BUC
python buc_sweep.py 1d 1.0 1e-1 1e-2 1e-3 1e-4 1e-5
# the eps=1e-6 BUC run is too long for the step-size search; it is run once at dt = 2.4 eps and appended
mv $R/buc_sweep_1d_1.0_1e-1_1e-2_1e-3_1e-4_1e-5.json $R/buc_sweep_1d_1.0_1e-1_1e-2_1e-3_1e-4_1e-5_1e-6.json
python buc_eps1e-6.py                     | tee $R/buc_1e6.log
python buc_sweep.py 2d 1.0 1e-2 1e-3 1e-4 1e-6

cd ..
python scripts/make_tables.py
python scripts/make_figures.py
