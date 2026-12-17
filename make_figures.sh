#!/bin/bash
# Draw all figures into output/ from the results in results/ (no raw data
# needed). Figs 2-7 run the gallery examples of the edgeofpy source tree
# (EDGEOFPY_SRC, see README).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
export MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl}
for f in figures/fig[1-9]_*.py; do
  echo "=== $f"
  "$PY" "$f"
done
