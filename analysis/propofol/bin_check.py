"""Condition-blind check of the avalanche bin, run before any comparison.

Pools all 80 recordings WITHOUT their level labels and applies the
pre-specified rule: keep 12 ms unless the median recording has < 1000
avalanches at 12 ms or > 5% of pooled avalanches involve every channel;
otherwise 8 ms if it meets both conditions, else 4 ms.

Usage: python analysis/propofol/bin_check.py [n_workers]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from chennu_io import RESULTS_DIR, load, recordings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from criticality import avalanche_measures  # noqa: E402

BINS_MS = (4, 8, 12)


def one(name):
    data, s_freq, _ = load(name)
    return avalanche_measures(data, s_freq, BINS_MS)[0]  # no labels kept


if __name__ == '__main__':
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with Pool(n_workers) as pool:
        res = pool.map(one, list(recordings()['name']))
    summary = {'n_recordings': len(res),
               'mean_iei_ms_median': float(np.median(
                   [r['mean_iei_ms'] for r in res]))}
    for b in BINS_MS:
        n = np.array([r[f'bin{b}']['n_avalanches'] for r in res])
        f = np.array([r[f'bin{b}']['frac_all_channels'] for r in res])
        summary[f'bin{b}'] = dict(
            n_avalanches_median=float(np.median(n)),
            n_avalanches_min=int(n.min()),
            frac_all_channels_pooled=float(np.nansum(f * n) / n.sum()),
            frac_all_channels_max=float(np.nanmax(f)))

    def ok(b):
        s = summary[f'bin{b}']
        return (s['n_avalanches_median'] >= 1000
                and s['frac_all_channels_pooled'] <= 0.05)

    summary['chosen_bin_ms'] = 12 if ok(12) else (8 if ok(8) else 4)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'bin_check.json').write_text(json.dumps(summary,
                                                          indent=1))
    print(json.dumps(summary, indent=1))
