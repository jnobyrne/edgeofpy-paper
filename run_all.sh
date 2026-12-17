#!/bin/bash
# Rerun every analysis behind the paper's results, in dependency order
# (several hours with 6 workers). Needs the raw data (see README).
# Usage: ./run_all.sh [n_workers]
set -euo pipefail
cd "$(dirname "$0")"
W=${1:-6}
PY=${PY:-.venv/bin/python}
export MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl}
run() { echo "=== $(date +%H:%M:%S) $*"; "$PY" "$@"; }

# The per-recording EEG scripts skip recordings whose output already exists
# (so that an interrupted run can resume). FRESH=1 ./run_all.sh starts over.
if [ "${FRESH:-0}" = 1 ]; then
  rm -rf results/propofol/measures \
    results/propofol/v2/avl results/propofol/v2/threshold.json \
    results/propofol/v2/threshold_details.npz \
    results/propofol/v2_tol1.5/avl results/propofol/v2_tol1.5/threshold.json \
    results/propofol/v2_tol1.5/threshold_details.npz
fi

# Spiking (Stringer et al. 2019): Fig 8
run analysis/spikes/main.py
run analysis/spikes/d2.py

# Propofol EEG (Chennu et al. 2016): Fig 9
run analysis/propofol/bin_check.py $W
run analysis/propofol/measures.py $W
run analysis/propofol/dcc.py $W 12
run analysis/propofol/stats.py 12
run analysis/propofol/avalanches_v2.py $W
V2_TOL=1.5 run analysis/propofol/avalanches_v2.py $W 0
run analysis/propofol/sigma_chi_v2.py $W
echo "=== $(date +%H:%M:%S) done"
