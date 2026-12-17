"""Run an edgeofpy gallery example and return its variables, so that the
paper figures use exactly the computations of the documentation.

The examples are taken from the edgeofpy source tree (tag v1.0.0): set
EDGEOFPY_SRC to its root (default: a clone named edgeofpy next to this
folder).
"""
import os
import runpy
from pathlib import Path

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402

SRC = Path(os.environ.get(
    'EDGEOFPY_SRC', Path(__file__).resolve().parents[2] / 'edgeofpy'))


def run_example(name):
    """Execute examples/plot_<name>.py; close its own figures."""
    path = SRC / 'examples' / f'plot_{name}.py'
    if not path.exists():
        raise FileNotFoundError(f'{path} (set EDGEOFPY_SRC)')
    show = plt.show
    plt.show = lambda *a, **k: None
    try:
        out = runpy.run_path(str(path), run_name='__example__')
    finally:
        plt.show = show
        plt.close('all')
    return out
