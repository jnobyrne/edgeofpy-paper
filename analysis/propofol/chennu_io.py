"""Read the Chennu et al. (2016) propofol sedation dataset.

doi:10.17863/CAM.68959 (CC BY 2.0 UK). 20 subjects x 4 sedation levels
(baseline, mild, moderate, recovery), 91-channel EEG at 250 Hz, filtered
0.5-45 Hz, average referenced, cleaned and cut into 10-s epochs by the
authors. The ``.set`` headers are MATLAB v7.3 (HDF5) files; the data are in
the ``.fdt`` files next to them (float32, channels x samples x epochs in
column-major order).
"""
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import CHENNU_DIR, RESULTS_DIR as _RESULTS  # noqa: E402

DATA_DIR = CHENNU_DIR / 'Sedation-RestingState'
RESULTS_DIR = _RESULTS / 'propofol'
LEVELS = {1: 'baseline', 2: 'mild', 3: 'moderate', 4: 'recovery'}
# Chennu et al.'s split, reproduced from the hit counts: drowsy if the 95%
# binomial interval of the hit rate at moderate sedation lies entirely below
# the baseline interval.
DROWSY = ['03', '06', '07', '08', '10', '14', '26']
# All recordings have the same 91 channels, but 79 of 80 store them in a
# different order. load() returns them in this fixed order: the EGI 129 net
# order, with 10-20 names where the authors gave them.
CH_NAMES = [
    'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'Fp2', 'E10', 'Fz', 'E12', 'E13',
    'E15', 'E16', 'E18', 'E19', 'E20', 'Fp1', 'E23', 'F3', 'E26', 'E27',
    'E28', 'E29', 'E30', 'E31', 'F7', 'E34', 'E35', 'C3', 'E37', 'E39',
    'E40', 'E41', 'E42', 'T3', 'E46', 'E47', 'E50', 'E51', 'P3', 'E53',
    'E54', 'E55', 'T5', 'E59', 'E60', 'E61', 'Pz', 'E65', 'E66', 'E67',
    'O1', 'E71', 'E72', 'Oz', 'E76', 'E77', 'E78', 'E79', 'E80', 'O2',
    'E84', 'E85', 'E86', 'E87', 'E90', 'E91', 'P4', 'E93', 'T6', 'E97',
    'E98', 'E101', 'E102', 'E103', 'C4', 'E105', 'E106', 'T4', 'E109',
    'E110', 'E111', 'E112', 'E115', 'E116', 'E117', 'E118', 'F8', 'E123',
    'F4', 'Cz']
TEN_TWENTY = [c for c in CH_NAMES if not c.startswith('E')]  # 20 channels


def _text(arr):
    return ''.join(map(chr, np.asarray(arr).ravel()))


def recordings():
    """Table of the 80 recordings, from ``datainfo.mat``.

    Columns: ``name`` (file stem), ``subject`` (e.g. '02'), ``level``
    (1-4), ``level_name``, ``propofol`` (measured plasma propofol
    concentration, ng/mL, 0 at baseline), ``rt`` (mean reaction time, ms),
    ``hits`` (correct responses out of 40) and ``group`` ('drowsy' or
    'responsive').
    """
    info = scipy.io.loadmat(DATA_DIR / 'datainfo.mat', squeeze_me=True)
    df = pd.DataFrame([list(r) for r in info['datainfo']],
                      columns=['name', 'level', 'propofol', 'rt', 'hits'])
    df['level'] = df['level'].astype(int)
    for c in ['propofol', 'rt', 'hits']:
        df[c] = df[c].astype(float)
    df['subject'] = df['name'].str[:2]
    df['level_name'] = df['level'].map(LEVELS)
    df['group'] = np.where(df['subject'].isin(DROWSY), 'drowsy',
                           'responsive')
    return df[['name', 'subject', 'level', 'level_name', 'propofol', 'rt',
               'hits', 'group']]


def load(name):
    """Load one recording.

    Returns
    -------
    data : 3d array, channels x samples x epochs (microvolts)
    s_freq : float
    ch_names : list of str, always equal to ``CH_NAMES``
    """
    set_path = DATA_DIR / f'{name}.set'
    with h5py.File(set_path, 'r') as h:
        eeg = h['EEG']
        n_chan = int(eeg['nbchan'][()].item())
        n_pnts = int(eeg['pnts'][()].item())
        n_ep = int(eeg['trials'][()].item())
        s_freq = float(eeg['srate'][()].item())
        fdt = _text(eeg['data'][()])
        labels = eeg['chanlocs']['labels']
        ch_names = [_text(h[labels[i, 0]][()]) for i in range(n_chan)]
    raw = np.fromfile(set_path.parent / fdt, dtype='<f4')
    if raw.size != n_chan * n_pnts * n_ep:
        raise ValueError(f'{fdt}: {raw.size} values, expected '
                         f'{n_chan} x {n_pnts} x {n_ep}')
    data = raw.reshape(n_ep, n_pnts, n_chan).transpose(2, 1, 0)
    if sorted(ch_names) != sorted(CH_NAMES):
        raise ValueError(f'{name}: unexpected channel set')
    order = [ch_names.index(c) for c in CH_NAMES]
    return data[order].astype(np.float64), s_freq, list(CH_NAMES)
