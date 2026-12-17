"""Per-recording criticality measures for the propofol data (settings in
criticality.py). Every measure except the DCC, plus the avalanche sizes and
durations for dcc.py. Writes results/propofol/measures/<name>.json and
<name>_avl.npz.

Usage: python analysis/propofol/measures.py [n_workers]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from chennu_io import RESULTS_DIR, TEN_TWENTY, load, recordings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from criticality import (avalanche_measures, band_power, chaos_k,  # noqa
                         covariance_dispersion, synchrony_measures)

OUT_DIR = RESULTS_DIR / 'measures'
BINS_MS = (4, 8, 12)   # 1, 2 and 3 samples at 250 Hz; 12 ms is the main bin


def run(row):
    name = row['name']  # row.name would be the index label
    out_json = OUT_DIR / f'{name}.json'
    if out_json.exists():
        return name, 'done before'
    data, s_freq, ch_names = load(name)
    res = dict(name=name, subject=row.subject, level=int(row.level),
               level_name=row.level_name, propofol=float(row.propofol),
               group=row.group, n_epochs=int(data.shape[2]))
    t = {}
    t0 = time.time()
    res['avalanche'], avl = avalanche_measures(data, s_freq, BINS_MS)
    np.savez(OUT_DIR / f'{name}_avl.npz', **avl)
    t['avalanche'] = time.time() - t0
    t0 = time.time()
    res['synchrony'] = synchrony_measures(data, s_freq)
    t['synchrony'] = time.time() - t0
    t0 = time.time()
    res['chaos_k'] = chaos_k(data, s_freq, ch_names, TEN_TWENTY)
    t['chaos'] = time.time() - t0
    res['norm_var'], res['lambda_max_N1e4'] = covariance_dispersion(
        data, s_freq)
    res['band_power_uv2'] = band_power(data, s_freq)
    res['seconds'] = t
    out_json.write_text(json.dumps(res, indent=1))
    return name, 'ok'


if __name__ == '__main__':
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recs = recordings()
    with Pool(n_workers) as pool:
        for i, (name, status) in enumerate(pool.imap_unordered(
                run, [r for _, r in recs.iterrows()])):
            print(i + 1, len(recs), name, status, flush=True)
