"""DCC stage: fitting ranges chosen once on the avalanches
pooled over all 80 recordings, without level labels; then the same ranges
and the same number of avalanches (the smallest count over recordings, 100
subsamples) for every recording.

Usage: python analysis/propofol/dcc.py [n_workers] [bin_ms]
"""
import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np

import edgeofpy as eop
from chennu_io import RESULTS_DIR, recordings

MEAS_DIR = RESULTS_DIR / 'measures'
OUT_DIR = RESULTS_DIR / 'dcc'


def load_avl(name, b):
    z = np.load(MEAS_DIR / f'{name}_avl.npz')
    return z[f'sizes_{b}'], z[f'durs_{b}']


def fit_one(args):
    name, b, size_range, dur_range, n_avl = args
    sizes, durs = load_avl(name, b)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = eop.estimate_dcc(sizes, durs, size_range=size_range,
                             dur_range=dur_range, n_avalanches=n_avl,
                             n_subsamples=100, rand_seed=0)
    keep = ('dcc', 'dcc_signed', 'tau', 'alpha', 'third', 'n_avalanches',
            'n_tail_sizes', 'n_tail_durations', 'size_decades',
            'dur_decades')
    out = {k: float(r[k]) for k in keep}
    out['warnings'] = sorted({str(x.message)[:100] for x in w})
    return name, out


if __name__ == '__main__':
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = list(recordings()['name'])
    avl = {n: load_avl(n, b) for n in names}
    sizes = np.concatenate([s for s, _ in avl.values()])
    durs = np.concatenate([d for _, d in avl.values()])
    n_min = int(min(len(s) for s, _ in avl.values()))

    pooled = eop.estimate_dcc(sizes, durs, xmin_sensitivity=True)
    size_range = tuple(pooled['size_range'])
    dur_range = tuple(pooled['dur_range'])
    summary = dict(bin_ms=b, n_recordings=len(names),
                   n_avalanches_pooled=int(len(sizes)),
                   n_avalanches_per_estimate=n_min,
                   size_range=size_range, dur_range=dur_range,
                   pooled={k: float(pooled[k]) for k in
                           ('dcc', 'dcc_signed', 'tau', 'alpha', 'third',
                            'size_decades', 'dur_decades')},
                   pooled_xmin_grid=np.asarray(
                       pooled['dcc_xmin_grid']).tolist(),
                   powerlaw_version=pooled['powerlaw_version'])
    print(json.dumps(summary, indent=1), flush=True)

    with Pool(n_workers) as pool:
        per_rec = dict(pool.map(fit_one, [(n, b, size_range, dur_range,
                                           n_min) for n in names]))
    summary['recordings'] = per_rec
    (OUT_DIR / f'dcc_bin{b}.json').write_text(
        json.dumps(summary, indent=1, default=float))
    print('done', len(per_rec), flush=True)
