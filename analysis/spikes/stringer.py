"""Avalanches, DCC and shape collapse in spontaneous Neuropixels spiking
(Stringer, Pachitariu, Steinmetz et al. 2019, Science; figshare
doi:10.25378/janelia.7739750, CC BY-NC 4.0). Three mice, eight probes
each, recorded simultaneously.

Per mouse: the spikes of all units (all probes) are pooled into one
population spike count series. The bin is the mean interval between
consecutive spikes of the pooled population (Beggs & Plenz 2003
convention), times BIN_FACTOR. An avalanche is a run of non-empty bins
(edgeofpy.detect_avalanches on the count series, max_iei = one bin).
estimate_dcc with automatic fitting ranges; fit_shape_collapse with the
package defaults.

Usage: python analysis/spikes/stringer.py MOUSE [bin_factor] [plot_dir]
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

import edgeofpy as eop  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import RESULTS_DIR, STRINGER_DIR  # noqa: E402

DATA_DIR = STRINGER_DIR
OUT_DIR = RESULTS_DIR / 'spikes'
MICE = ('Krebs', 'Waksman', 'Robbins')


def load(mouse):
    """Pooled spike times (s) and the number of units."""
    m = sio.loadmat(DATA_DIR / 'spks' / f'spks{mouse}_Feb18.mat',
                    squeeze_me=True, struct_as_record=False)
    st = [np.asarray(p.st, float) for p in m['spks']]
    n_units = int(sum(len(np.unique(p.clu)) for p in m['spks']))
    return np.sort(np.concatenate(st)), n_units


def population_avalanches(st, bin_factor):
    t0, t1 = st[0], st[-1]
    dt = np.mean(np.diff(st)) * bin_factor
    edges = np.arange(t0, t1 + dt, dt)
    counts = np.histogram(st, edges)[0].astype(np.int64)
    avls = eop.detect_avalanches(counts, s_freq=1 / dt, max_iei=dt)[0]
    return avls, dt, counts


def log_pdf(x, n=50):
    edges = np.unique(np.round(np.logspace(0, np.log10(x.max() + 1), n)))
    h, _ = np.histogram(x, bins=edges)
    p = h / (len(x) * np.diff(edges))
    p[h == 0] = np.nan
    return np.sqrt(edges[:-1] * edges[1:]), p


def plot(mouse, res, s, d, sc, path):
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.2))
    x, p = log_pdf(s)
    ax[0].plot(x, p, 'k', lw=1.5)
    lo, hi = res['size_range']
    hi = hi or s.max()
    xs = np.array([lo, hi])
    ax[0].plot(xs, p[np.searchsorted(x, lo)] * (xs / lo) ** -res['tau'],
               'r--', label=f"τ = {res['tau']:.2f}")
    ax[0].plot([1, 1e3], [0.5, 0.5e-3 ** 1.5], 'k:', lw=1,
               label='τ = 1.5')
    ax[0].set(xlabel='Size (spikes)', ylabel='P(size)',
              title=f"sizes: fit range {lo:.0f}–{hi:.0f} "
              f"({res['size_decades']:.1f} decades)")
    x, p = log_pdf(d, 35)
    ax[1].plot(x, p, 'k', lw=1.5)
    lo, hi = res['dur_range']
    hi = hi or d.max()
    xd = np.array([lo, hi])
    ax[1].plot(xd, p[np.searchsorted(x, lo)] * (xd / lo) ** -res['alpha'],
               'r--', label=f"α = {res['alpha']:.2f}")
    ax[1].plot([1, 1e2], [0.5, 0.5e-4], 'k:', lw=1, label='α = 2')
    ax[1].set(xlabel='Duration (bins)', ylabel='P(duration)',
              title=f"durations: fit range {lo:.0f}–{hi:.0f} "
              f"({res['dur_decades']:.1f} decades)")
    T = np.unique(d)
    n = np.array([(d == t).sum() for t in T])
    m = np.array([s[d == t].mean() for t in T])
    ok = n >= 10
    ax[2].plot(T[ok], m[ok], 'k.-', ms=3, lw=1)
    pred = (res['alpha'] - 1) / (res['tau'] - 1)
    ax[2].plot(T[ok], m[ok][0] * (T[ok] / T[ok][0]) ** pred, 'r--',
               label=f'(α−1)/(τ−1) = {pred:.2f}')
    ax[2].plot(T[ok], m[ok][0] * (T[ok] / T[ok][0]) ** res['third'], 'b:',
               label=f"fitted third = {res['third']:.2f}")
    ax[2].set(xlabel='Duration (bins)', ylabel='⟨size⟩ | duration',
              title=f"DCC = {res['dcc']:.3f}")
    for a in ax[:3]:
        a.set_xscale('log')
        a.set_yscale('log')
        a.grid(alpha=0.3, lw=0.4)
        a.legend(frameon=False, fontsize=8)
    durs = sc['durations']
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(durs)))
    for c, t in zip(cmap, durs):
        ax[3].plot(np.arange(t) / (t - 1), sc['raw_profiles'][t], color=c)
        ax[4].plot(sc['x'], sc['profiles'][t], color=c)
    ax[3].set(xlabel='t / T', ylabel='Spikes per bin',
              title=f'mean profiles, T = {durs.min()}–{durs.max()} bins')
    ax[4].set(xlabel='t / T', ylabel='Profile / T^γ',
              title=f"collapse: γ = {sc['gamma']:.2f}, third − 1 = "
              f"{sc['third'] - 1:.2f}")
    fig.suptitle(f"Stringer et al. 2019, mouse {mouse}: "
                 f"{res['n_units']} units, {res['minutes']:.0f} min, bin "
                 f"{res['bin_ms']:.3f} ms, {res['n_avalanches']:,} "
                 'avalanches. Dotted: mean-field slopes.', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main(mouse, bin_factor=1.0, plot_dir=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    st, n_units = load(mouse)
    avls, dt, counts = population_avalanches(st, bin_factor)
    s = np.array([a['size'] for a in avls])
    d = np.array([a['dur_bin'] for a in avls])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = eop.estimate_dcc(s, d, xmin_sensitivity=True)
        sc = eop.fit_shape_collapse(avls)
    res = dict(mouse=mouse, n_units=n_units, minutes=(st[-1] - st[0]) / 60,
               n_spikes=int(len(st)), bin_factor=bin_factor,
               bin_ms=dt * 1e3, frac_empty_bins=float(np.mean(counts == 0)),
               n_avalanches=int(len(s)), max_size=int(s.max()),
               max_dur=int(d.max()),
               size_range=[None if v is None else float(v)
                           for v in r['size_range']],
               dur_range=[None if v is None else float(v)
                          for v in r['dur_range']],
               **{k: float(r[k]) for k in ('dcc', 'tau', 'alpha', 'third',
                                           'size_decades', 'dur_decades')},
               dcc_xmin_grid=np.asarray(r['dcc_xmin_grid']).tolist(),
               collapse=dict(gamma=float(sc['gamma']),
                             third=float(sc['third']),
                             gamma_vs_third=float(abs(sc['third'] - 1
                                                      - sc['gamma'])),
                             collapse_error=float(sc['collapse_error']),
                             durations=[int(t) for t in sc['durations']],
                             gamma_by_min_dur={str(k): float(v) for k, v in
                                               sc['gamma_by_min_dur']
                                               .items()}),
               warnings=sorted({str(x.message)[:120] for x in w}),
               seconds=time.time() - t_start)
    tag = f'{mouse}_bin{bin_factor:g}'
    (OUT_DIR / f'{tag}.json').write_text(json.dumps(res, indent=1))
    plot(mouse, res, s, d, sc, Path(plot_dir or OUT_DIR) /
         f'spikes_{tag}.png')
    print(json.dumps({k: v for k, v in res.items()
                      if k != 'dcc_xmin_grid'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0,
         sys.argv[3] if len(sys.argv) > 3 else None)
