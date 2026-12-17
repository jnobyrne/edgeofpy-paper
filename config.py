"""Paths shared by the analysis and figure scripts.

Set the data locations with the environment variables CHENNU_DIR and
STRINGER_DIR (default: data/chennu and data/stringer2019 in this folder).
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / 'results'
FIG_DIR = HERE / 'output'
TEX_FIG_DIR = FIG_DIR  # alias used by the figure scripts
# Propofol sedation EEG (Chennu et al. 2016), doi:10.17863/CAM.68959.
CHENNU_DIR = Path(os.environ.get(
    'CHENNU_DIR', HERE / 'data' / 'chennu')).expanduser()
# Neuropixels spontaneous spiking (Stringer et al. 2019),
# doi:10.25378/janelia.7739750.
STRINGER_DIR = Path(os.environ.get(
    'STRINGER_DIR', HERE / 'data' / 'stringer2019')).expanduser()
