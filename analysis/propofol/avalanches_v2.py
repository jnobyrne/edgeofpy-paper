"""Avalanche analysis, version 2 (Fig 9A-D).

Changes from the pre-specified avalanche analysis, after the diagnosis of
the steep exponents (the automatic xmin fitted the finite-size cutoff):

1. Event threshold: one threshold for all 80 recordings, the amplitude at
   which the pooled amplitude distribution departs from a Gaussian
   (edgeofpy.gaussian_threshold, defaults; Shriki et al. 2013), instead of
   2 SD.
2. Bin: 16 ms (4 samples at 250 Hz), instead of 12 ms.
3. Fitting ranges, fixed for all recordings and chosen on the avalanches
   pooled over all recordings without level labels:
   - sizes from 1 to 1.5 x the number of channels (Shriki et al. 2013);
   - durations from 1 bin to the longest duration whose mean size is
     within the size range (at least 10 avalanches per duration), so that
     the duration fit covers the same avalanches as the size fit.
4. Per recording: tau, alpha, third exponent and DCC with these ranges and
   the same number of avalanches (smallest count over recordings, 100
   subsamples), and the branching ratio; mixed model on plasma propofol
   and recovery vs baseline, as in stats.py.
5. Pooled by level: avalanches of all subjects pooled per level, the same
   number of avalanches per level (median of 20 draws), paired subject
   bootstrap, as in dcc_group.py.

Requires edgeofpy >= 0.3.0 (gaussian_threshold).

Writes results/propofol/v2/: threshold.json, avl/<name>.npz and .json,
ranges.json, recordings.json, group.json, stats.csv.

Usage: [V2_TOL=2.0] python analysis/propofol/avalanches_v2.py [n_workers]
       [n_boot]   (n_boot 0: no pooled-by-level bootstrap)
"""
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.stats as st

import edgeofpy as eop
from chennu_io import DATA_DIR, RESULTS_DIR, load, recordings, _text
from stats import mixed_slope, rank_biserial

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avalanche_extras import avalanches  # noqa: E402

import os  # noqa: E402

# tol of gaussian_threshold; other values (exploration) go to their own
# folder. Set with the environment variable V2_TOL.
TOL = float(os.environ.get('V2_TOL', '2.0'))
OUT = RESULTS_DIR / ('v2' if TOL == 2.0 else f'v2_tol{TOL:g}')
BIN_MS = 16
N_CHAN = 91
SIZE_RANGE = (1, int(1.5 * N_CHAN))
MIN_PER_DUR = 10
LEVELS = ['baseline', 'mild', 'moderate', 'recovery']
KEYS = ('dcc', 'dcc_signed', 'tau', 'alpha', 'third', 'size_decades',
        'dur_decades')


def concat_memmap(name):
    """Channels x samples (epochs concatenated) as a read-only memmap of
    the .fdt file. Channel order as stored, which does not matter for the
    pooled amplitude distribution."""
    with h5py.File(DATA_DIR / f'{name}.set', 'r') as h:
        eeg = h['EEG']
        n_chan = int(eeg['nbchan'][()].item())
        n_pnts = int(eeg['pnts'][()].item())
        n_ep = int(eeg['trials'][()].item())
        fdt = _text(eeg['data'][()])
    m = np.memmap(DATA_DIR / fdt, dtype='<f4', mode='r',
                  shape=(n_ep * n_pnts, n_chan))
    return m.T


def pooled_threshold(names):
    thr, det = eop.gaussian_threshold([concat_memmap(n) for n in names],
                                      tol=TOL, return_details=True)
    out = dict(threshold=thr, tol=det['tol'],
               gaussian_params=det['gaussian_params'])
    np.savez(OUT / 'threshold_details.npz', bin_centers=det['bin_centers'],
             density=det['density'], gaussian=det['gaussian'])
    return out


def detect_one(args):
    name, thr = args
    data, s_freq, _ = load(name)
    n_chan, n_samp, n_seg = data.shape
    concat = data.transpose(0, 2, 1).reshape(n_chan, -1)
    events = eop.binarized_events(concat, threshold=thr)
    events = events.reshape(n_chan, n_seg, n_samp).transpose(0, 2, 1)
    avls = avalanches(events, s_freq, BIN_MS)
    s = np.array([a['size'] for a in avls], dtype=np.int32)
    d = np.array([a['dur_bin'] for a in avls], dtype=np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        br = float(eop.avl_branching_ratio(avls))
    np.savez(OUT / 'avl' / f'{name}.npz', sizes=s, durs=d)
    info = dict(n_avalanches=int(len(s)), branching_ratio=br,
                max_size=int(s.max()), max_dur=int(d.max()),
                event_rate_hz=float(events.sum() / events.size * s_freq))
    (OUT / 'avl' / f'{name}.json').write_text(json.dumps(info))
    return name, info


def load_avl(name):
    z = np.load(OUT / 'avl' / f'{name}.npz')
    return z['sizes'], z['durs']


def choose_ranges(names):
    s = np.concatenate([load_avl(n)[0] for n in names])
    d = np.concatenate([load_avl(n)[1] for n in names])
    T = np.unique(d)
    n = np.array([(d == t).sum() for t in T])
    m = np.array([s[d == t].mean() for t in T])
    ok = (n >= MIN_PER_DUR) & (m <= SIZE_RANGE[1])
    # longest run of durations from 1 that satisfy both conditions
    t_max = int(T[np.argmin(ok)] - 1) if not ok.all() else int(T[-1])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = eop.estimate_dcc(s, d, size_range=SIZE_RANGE,
                             dur_range=(1, t_max))
    pooled = {k: float(r[k]) for k in KEYS}
    pooled['n_tail_sizes'] = int(r['n_tail_sizes'])
    pooled['n_tail_durations'] = int(r['n_tail_durations'])
    return dict(size_range=SIZE_RANGE, dur_range=(1, t_max),
                n_avalanches_pooled=int(len(s)), pooled=pooled,
                mean_size_by_dur={int(a): float(b) for a, b in
                                  zip(T[:t_max + 5], m[:t_max + 5])},
                warnings=sorted({str(x.message)[:100] for x in w}))


def fit_one(args):
    name, size_range, dur_range, n_avl = args
    s, d = load_avl(name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = eop.estimate_dcc(s, d, size_range=size_range,
                             dur_range=dur_range, n_avalanches=n_avl,
                             n_subsamples=100, rand_seed=0)
    out = {k: float(r[k]) for k in KEYS}
    out['warnings'] = sorted({str(x.message)[:100] for x in w})
    return name, out


def fit_levels(avl, subjects, size_range, dur_range, n_avl, rng):
    out = {}
    for lv in LEVELS:
        s = np.concatenate([avl[(sub, lv)][0] for sub in subjects])
        d = np.concatenate([avl[(sub, lv)][1] for sub in subjects])
        idx = rng.choice(len(s), size=n_avl, replace=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = eop.estimate_dcc(s[idx], d[idx], size_range=size_range,
                                 dur_range=dur_range)
        out[lv] = {k: float(r[k]) for k in KEYS}
    return out


def group_avl():
    recs = recordings()
    return {(r['subject'], r['level_name']): load_avl(r['name'])
            for _, r in recs.iterrows()}, sorted(recs['subject'].unique())


def boot_one(args):
    seed, size_range, dur_range, n_avl = args
    avl, subjects = group_avl()
    rng = np.random.default_rng(seed)
    subs = list(rng.choice(subjects, size=len(subjects), replace=True))
    n_ok = min(n_avl, *(sum(len(avl[(s, lv)][0]) for s in subs)
                       for lv in LEVELS))
    return fit_levels(avl, subs, size_range, dur_range, n_ok, rng)


def group(pool, size_range, dur_range, n_boot):
    avl, subjects = group_avl()
    counts = {lv: int(sum(len(avl[(s, lv)][0]) for s in subjects))
              for lv in LEVELS}
    n_avl = min(counts.values())
    rng = np.random.default_rng(0)
    draws = [fit_levels(avl, subjects, size_range, dur_range, n_avl, rng)
             for _ in range(20)]
    point = {lv: {k: float(np.median([dr[lv][k] for dr in draws]))
                  for k in KEYS} for lv in LEVELS}
    boots = pool.map(boot_one, [(1000 + i, size_range, dur_range, n_avl)
                                for i in range(n_boot)])
    ci, diffs = {}, {}
    for k in ('dcc', 'dcc_signed', 'tau', 'alpha', 'third'):
        ci[k] = {lv: np.percentile([b[lv][k] for b in boots],
                                   [2.5, 97.5]).tolist() for lv in LEVELS}
        for lv in LEVELS[1:]:
            v = np.array([b[lv][k] - b['baseline'][k] for b in boots])
            diffs[f'{k}:{lv}-baseline'] = dict(
                estimate=point[lv][k] - point['baseline'][k],
                ci95=np.percentile(v, [2.5, 97.5]).tolist(),
                p_boot=float(min(1.0, 2 * min(np.mean(v <= 0),
                                                np.mean(v >= 0)))))
    return dict(pooled_counts=counts, n_avalanches_per_fit=n_avl,
                n_boot=n_boot, point=point, ci95=ci, differences=diffs)


def stats(per_rec, info):
    recs = recordings()
    rows = []
    for _, r in recs.iterrows():
        rows.append(dict(subject=r['subject'], level_name=r['level_name'],
                         propofol=r['propofol'],
                         branching_ratio=info[r['name']]['branching_ratio'],
                         n_avalanches=info[r['name']]['n_avalanches'],
                         **per_rec[r['name']]))
    df = pd.DataFrame(rows).drop(columns='warnings')
    df.to_csv(OUT / 'table.csv', index=False)
    res = []
    # (size_decades and dur_decades are fixed by the common ranges)
    for m in ('tau', 'alpha', 'third', 'dcc', 'dcc_signed',
              'branching_ratio'):
        slope, se, p = mixed_slope(df, m)
        x = df.pivot(index='subject', columns='level_name', values=m)
        rec = st.wilcoxon(x['recovery'], x['baseline'])
        res.append(dict(measure=m, slope_sd_per_100ngml=slope, se=se, p=p,
                        **{f'median_{lv}': x[lv].median() for lv in LEVELS},
                        recovery_vs_baseline_r=rank_biserial(
                            (x['recovery'] - x['baseline']).to_numpy()),
                        recovery_vs_baseline_p=rec.pvalue))
    res = pd.DataFrame(res)
    res.to_csv(OUT / 'stats.csv', index=False)
    return res


if __name__ == '__main__':
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n_boot = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    (OUT / 'avl').mkdir(parents=True, exist_ok=True)
    names = list(recordings()['name'])

    thr_file = OUT / 'threshold.json'
    if not thr_file.exists():
        thr_file.write_text(json.dumps(pooled_threshold(names), indent=1))
    thr = json.loads(thr_file.read_text())['threshold']
    print('pooled Gaussian threshold', thr, 'SD', flush=True)

    with Pool(n_workers) as pool:
        todo = [n for n in names if not (OUT / 'avl' / f'{n}.json').exists()]
        pool.map(detect_one, [(n, thr) for n in todo])
        info = {n: json.loads((OUT / 'avl' / f'{n}.json').read_text())
                for n in names}
        print('detected; avalanches per recording: min',
              min(v['n_avalanches'] for v in info.values()), flush=True)

        ranges = choose_ranges(names)
        (OUT / 'ranges.json').write_text(json.dumps(ranges, indent=1))
        print(json.dumps({k: ranges[k] for k in
                          ('size_range', 'dur_range', 'pooled',
                           'warnings')}, indent=1), flush=True)
        sr, dr = tuple(ranges['size_range']), tuple(ranges['dur_range'])

        n_min = min(v['n_avalanches'] for v in info.values())
        per_rec = dict(pool.map(fit_one, [(n, sr, dr, n_min)
                                          for n in names]))
        (OUT / 'recordings.json').write_text(json.dumps(
            dict(n_avalanches_per_estimate=n_min, recordings=per_rec),
            indent=1))
        res = stats(per_rec, info)
        print(res.round(4).to_string(index=False), flush=True)

        if n_boot == 0:
            sys.exit(0)
        g = group(pool, sr, dr, n_boot)
        (OUT / 'group.json').write_text(json.dumps(g, indent=1))
    print(json.dumps({k: g[k] for k in ('pooled_counts',
                                        'n_avalanches_per_fit', 'point')},
                     indent=1))
    for k, v in g['differences'].items():
        print(f"{k:28s} {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, "
              f"{v['ci95'][1]:+.3f}]  p_boot {v['p_boot']:.3f}")
