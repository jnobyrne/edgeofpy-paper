"""Spiking application: Stringer, Pachitariu, Steinmetz et al. (2019),
eight-probe Neuropixels recordings of spontaneous activity in three mice
(figshare doi:10.25378/janelia.7739750, CC BY-NC 4.0).

Requires edgeofpy >= 0.3.0 (bin_spikes, detect_avalanches pop_threshold,
fit_shape_collapse tau/alpha).

1. Avalanches, all units pooled.
   - Conventional definition: bin = mean inter-spike interval of the pooled
     spikes, an avalanche is a run of non-empty bins.
   - Thresholded definition: bins of 1, 2, 5 and 10 ms; an avalanche is an
     excursion of the population count above its median
     (pop_threshold='median'); size = spikes above the median.
   For each: estimate_dcc (automatic ranges) and fit_shape_collapse with
   its tau and alpha (dcc_collapse: gamma against tau and alpha).
2. Covariance dispersion and lambda_max (Dahmen et al. 2019), per probe:
   units with a mean rate of at least MIN_RATE_HZ, spike counts in windows
   of 0.5, 1, 2 and 5 s, N = 1e4 as for the EEG.

Writes results/spikes/main_<mouse>.json and main_<mouse>_avl.npz.

Usage: python analysis/spikes/main.py [mouse ...]
"""
import json
import sys
import time
import warnings

import numpy as np
import scipy.io as sio

import edgeofpy as eop
from stringer import DATA_DIR, MICE, OUT_DIR

BINS_MS = (1, 2, 5, 10)
MAIN_BIN_MS = 2
WINDOWS_S = (0.5, 1, 2, 5)
COUNT_BIN_S = 0.1
MIN_RATE_HZ = 0.5
N_LAMBDA = 1e4


def load(mouse):
    """Spike times per unit (list of arrays) and probe index per unit."""
    m = sio.loadmat(DATA_DIR / 'spks' / f'spks{mouse}_Feb18.mat',
                    squeeze_me=True, struct_as_record=False)
    units, probe = [], []
    for k, p in enumerate(m['spks']):
        st, clu = np.asarray(p.st, float), np.asarray(p.clu)
        order = np.argsort(clu, kind='stable')
        st, clu = st[order], clu[order]
        ids, start = np.unique(clu, return_index=True)
        for chunk in np.split(st, start[1:]):
            units.append(np.sort(chunk))
            probe.append(k)
    return units, np.array(probe)


def avalanche_stats(counts, dt, pop_threshold):
    avls = eop.detect_avalanches(counts, 1 / dt, max_iei=dt,
                                 pop_threshold=pop_threshold)[0]
    s = np.array([a['size'] for a in avls])
    d = np.array([a['dur_bin'] for a in avls])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = eop.estimate_dcc(s, d, xmin_sensitivity=True)
        sc = eop.fit_shape_collapse(avls, tau=r['tau'], alpha=r['alpha'])
    out = dict(bin_ms=dt * 1e3, n_avalanches=int(len(s)),
               max_size=int(s.max()), max_dur=int(d.max()),
               size_range=[None if v is None else float(v)
                           for v in r['size_range']],
               dur_range=[None if v is None else float(v)
                          for v in r['dur_range']],
               **{k: float(r[k]) for k in ('dcc', 'tau', 'alpha', 'third',
                                           'size_decades', 'dur_decades')},
               dcc_xmin_grid=np.asarray(r['dcc_xmin_grid']).tolist(),
               gamma=float(sc['gamma']),
               collapse_third=float(sc['third']),
               dcc_collapse=float(sc['dcc_collapse']),
               gamma_vs_third=float(abs(sc['third'] - 1 - sc['gamma'])),
               collapse_error=float(sc['collapse_error']),
               collapse_durations=[int(sc['durations'].min()),
                                   int(sc['durations'].max())],
               gamma_by_min_dur={str(k): float(v) for k, v in
                                 sc['gamma_by_min_dur'].items()},
               warnings=sorted({str(x.message)[:100] for x in w}))
    profiles = {int(T): np.asarray(p) for T, p in sc['raw_profiles'].items()}
    return out, s, d, profiles


def dispersion(units, probe, t0, t1):
    out = {}
    counts, _ = eop.bin_spikes(units, COUNT_BIN_S, t_start=t0, t_stop=t1)
    rate = counts.sum(axis=1) / (t1 - t0)
    for k in np.unique(probe):
        keep = (probe == k) & (rate >= MIN_RATE_HZ)
        res = {'n_units': int(keep.sum())}
        for win in WINDOWS_S:
            lam, nv, _ = eop.lambda_max(counts[keep], 1 / COUNT_BIN_S,
                                        N=N_LAMBDA, trial_len_sec=win)
            res[str(win)] = dict(lambda_max=float(lam), norm_var=float(nv))
        out[int(k)] = res
    return out


def main(mouse):
    t_start = time.time()
    units, probe = load(mouse)
    pooled = np.sort(np.concatenate(units))
    t0, t1 = pooled[0], pooled[-1]
    res = dict(mouse=mouse, n_units=len(units), minutes=(t1 - t0) / 60,
               n_spikes=int(len(pooled)), avalanches={})
    arrays = {}

    counts, dt = eop.bin_spikes(pooled, 'mean_isi')
    r, s, d, _ = avalanche_stats(counts, dt, None)
    res['avalanches']['mean_isi'] = r
    arrays.update(sizes_mean_isi=s, durs_mean_isi=d)
    print(mouse, 'mean ISI', round(r['tau'], 2), round(r['dcc'], 3),
          flush=True)

    for b in BINS_MS:
        counts, dt = eop.bin_spikes(pooled, b / 1e3)
        r, s, d, prof = avalanche_stats(counts, dt, 'median')
        r['threshold'] = int(np.floor(np.median(counts)))
        res['avalanches'][f'{b}ms'] = r
        arrays.update({f'sizes_{b}ms': s, f'durs_{b}ms': d})
        if b == MAIN_BIN_MS:
            for T, p in prof.items():
                arrays[f'profile_{b}ms_T{T}'] = p
        print(mouse, b, 'ms', round(r['tau'], 2), round(r['alpha'], 2),
              round(r['dcc'], 3), 'gamma', round(r['gamma'], 2),
              'dcc_collapse', round(r['dcc_collapse'], 3), flush=True)

    res['dispersion'] = dispersion(units, probe, t0, t1)
    res['seconds'] = time.time() - t_start
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f'main_{mouse}.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT_DIR / f'main_{mouse}_avl.npz', **arrays)


if __name__ == '__main__':
    for mouse in (sys.argv[1:] or MICE):
        main(mouse)
