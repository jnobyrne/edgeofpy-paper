"""Distance to criticality d2 (Sooter et al. 2026) of the population spike
count in the Neuropixels recordings of Stringer et al. (2019).

Settings as in Sooter et al. (2026) for spike data: population spike count
(all units pooled) in 40-ms bins, AR model of order 10.

1. Whole recording: d2 with the Yule-Walker fit, and with the
   maximum-likelihood fit for the error bar.
2. Rate-matched Poisson surrogates: Poisson counts with the same mean count
   per bin (N_SURR surrogates).
3. Sliding windows of 60 s, every 10 s (maximum likelihood, error bars),
   for the data and one Poisson surrogate.
4. Per probe: the population count of each probe's units.
5. Dependence on the time bin and the model order (whole recording).
6. Stationary null for the sliding windows: a Gaussian AR(10) series with
   the coefficients and noise variance fitted to the whole recording, same
   length, same windows. Its window-to-window SD shows how much d2 varies
   from estimation alone, to compare with the error bars and the data.

Requires edgeofpy >= 0.4.0 (d_beta). Writes results/spikes/d2_<mouse>.json
and d2_<mouse>.npz (sliding-window series).

Usage: python analysis/spikes/d2.py [mouse ...]
"""
import json
import sys
import time

import numpy as np
from scipy.signal import lfilter

import edgeofpy as eop
from main import load
from stringer import MICE, OUT_DIR

BIN_S = 0.04
ORDER = 10
WIN_S, STEP_S = 60.0, 10.0
N_SURR = 10
BINS_S = (0.01, 0.02, 0.04, 0.1)
ORDERS = (5, 10, 20)


def d2(x, method='yule-walker', order=ORDER):
    r = eop.d_beta(x, order, method=method)
    return r['d'], r['d_se']


def main(mouse):
    t_start = time.time()
    rng = np.random.default_rng(sum(map(ord, mouse)))
    units, probe = load(mouse)
    pooled = np.sort(np.concatenate(units))
    t0, t1 = pooled[0], pooled[-1]
    counts, _ = eop.bin_spikes(pooled, BIN_S, t_start=t0, t_stop=t1)
    counts = counts.astype(float)
    res = dict(mouse=mouse, n_units=len(units), minutes=(t1 - t0) / 60,
               bin_s=BIN_S, order=ORDER, n_bins=int(counts.size),
               mean_count=float(counts.mean()))

    d_yw, _ = d2(counts)
    d_ml, se_ml = d2(counts, 'mle')
    surr = [d2(rng.poisson(counts.mean(), counts.size).astype(float))[0]
            for _ in range(N_SURR)]
    res['whole'] = dict(d2_yw=d_yw, d2_mle=d_ml, d2_mle_se=se_ml,
                        surrogate_mean=float(np.mean(surr)),
                        surrogate_sd=float(np.std(surr)))
    print(mouse, 'd2', round(d_yw, 5), 'mle', round(d_ml, 5), '+/-',
          round(se_ml, 5), '| Poisson', round(np.mean(surr), 4), flush=True)

    # sliding windows
    win, step = int(round(WIN_S / BIN_S)), int(round(STEP_S / BIN_S))
    starts = np.arange(0, counts.size - win + 1, step)
    surr_series = rng.poisson(counts.mean(), counts.size).astype(float)
    sw = np.array([d2(counts[s:s + win], 'mle') for s in starts])
    sw_surr = np.array([d2(surr_series[s:s + win], 'mle')
                        for s in starts])
    rate = np.array([counts[s:s + win].mean() for s in starts]) / BIN_S
    res['sliding'] = dict(
        win_s=WIN_S, step_s=STEP_S, n_windows=int(len(starts)),
        d2_median=float(np.median(sw[:, 0])),
        d2_iqr=np.percentile(sw[:, 0], [25, 75]).tolist(),
        d2_se_median=float(np.median(sw[:, 1])),
        surrogate_median=float(np.median(sw_surr[:, 0])),
        rho_d2_rate=float(np.corrcoef(np.argsort(np.argsort(sw[:, 0])),
                                      np.argsort(np.argsort(rate)))[0, 1]))
    print(mouse, 'sliding: median d2', round(res['sliding']['d2_median'], 5),
          'IQR', np.round(res['sliding']['d2_iqr'], 5), 'median SE',
          round(res['sliding']['d2_se_median'], 5), flush=True)

    # stationary AR null with the spectrum of the whole recording
    fit = eop.fit_ar(counts, ORDER)
    burn = 5000
    noise = rng.standard_normal(counts.size + burn) * np.sqrt(fit['sigma'])
    null = lfilter([1], np.r_[1, -np.asarray(fit['phi'])], noise)[burn:]
    sw_null = np.array([d2(null[s:s + win], 'mle') for s in starts])
    res['sliding'].update(
        d2_sd=float(np.std(sw[:, 0])),
        null_d2_mean=float(np.mean(sw_null[:, 0])),
        null_d2_sd=float(np.std(sw_null[:, 0])),
        null_se_median=float(np.median(sw_null[:, 1])))
    print(mouse, 'window SD', round(res['sliding']['d2_sd'], 5),
          '| stationary null: SD', round(res['sliding']['null_d2_sd'], 5),
          'median SE', round(res['sliding']['null_se_median'], 5), flush=True)

    # per probe
    per_probe = {}
    for k in np.unique(probe):
        sel = np.sort(np.concatenate([u for u, p in zip(units, probe)
                                      if p == k]))
        c, _ = eop.bin_spikes(sel, BIN_S, t_start=t0, t_stop=t1)
        per_probe[int(k)] = dict(n_units=int(np.sum(probe == k)),
                                 d2=d2(c.astype(float))[0])
    res['per_probe'] = per_probe

    # time bin and model order
    grid = {}
    for b in BINS_S:
        c, _ = eop.bin_spikes(pooled, b, t_start=t0, t_stop=t1)
        for n in ORDERS:
            grid[f'{int(b * 1000)}ms_order{n}'] = d2(c.astype(float),
                                                     order=n)[0]
    res['bin_order'] = grid
    res['seconds'] = time.time() - t_start
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f'd2_{mouse}.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT_DIR / f'd2_{mouse}.npz', t_center=(
        starts + win / 2) * BIN_S, d2=sw[:, 0], d2_se=sw[:, 1],
        d2_surrogate=sw_surr[:, 0], rate_hz=rate)


if __name__ == '__main__':
    for m in (sys.argv[1:] or MICE):
        main(m)
