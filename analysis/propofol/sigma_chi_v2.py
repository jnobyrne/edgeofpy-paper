"""Branching ratio and susceptibility (Fig 9H, L) with the version-2
avalanche settings: one Gaussian threshold for all recordings
(results/propofol/v2/threshold.json, 2.8 SD) and a 16-ms bin, so that every
avalanche-based measure in Fig 9 uses the same events and bin.

The branching ratio is read from results/propofol/v2/avl/<name>.json
(avalanches_v2.py). The susceptibility is computed here as in
criticality.avalanche_measures: events over the concatenated epochs,
events counted in 16-ms bins within each epoch, susceptibility per epoch,
mean over epochs.

Statistics as in stats.py: linear mixed model of the z-scored measure on
plasma propofol (per 100 ng/mL) with a random intercept per subject;
Wilcoxon signed-rank test of recovery vs baseline with the matched-pairs
rank-biserial r; Mann-Whitney test of the baseline-to-moderate change,
drowsy vs responsive.

Writes results/propofol/v2/sigma_chi.csv (per recording) and
results/propofol/v2/stats_sigma_chi.csv.

Usage: python analysis/propofol/sigma_chi_v2.py [n_workers]
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.stats as st

import edgeofpy as eop
from chennu_io import RESULTS_DIR, load, recordings
from stats import mixed_slope, rank_biserial

V2 = RESULTS_DIR / 'v2'
BIN_MS = 16
LEVELS = ('baseline', 'mild', 'moderate', 'recovery')


def chi_one(args):
    name, thr = args
    data, s_freq, _ = load(name)
    n_chan, n_samp, n_seg = data.shape
    concat = data.transpose(0, 2, 1).reshape(n_chan, -1)
    events = eop.binarized_events(concat, threshold=thr)
    events = events.reshape(n_chan, n_seg, n_samp).transpose(0, 2, 1)
    width = int(round(BIN_MS / 1e3 * s_freq))
    chi = [eop.susceptibility(eop.time_bin_events(events[:, :, seg], width),
                              n_units=n_chan)[0] for seg in range(n_seg)]
    return name, float(np.mean(chi))


def stats(df):
    wide = df.pivot(index='subject', columns='level_name')
    grp = df.drop_duplicates('subject').set_index('subject')['group']
    rows = []
    for m in ('branching_ratio', 'susceptibility'):
        beta, se, p = mixed_slope(df, m)
        x = wide[m]
        rec = st.wilcoxon(x['recovery'], x['baseline'])
        chg = x['moderate'] - x['baseline']
        dz, rz = chg[grp == 'drowsy'], chg[grp == 'responsive']
        rows.append(dict(
            measure=m, slope_sd_per_100ngml=beta, slope_se=se,
            z=beta / se, p=p,
            **{f'median_{lv}': x[lv].median() for lv in LEVELS},
            recovery_vs_baseline_r=rank_biserial(
                (x['recovery'] - x['baseline']).to_numpy()),
            recovery_vs_baseline_p=rec.pvalue,
            change_mod_drowsy=dz.median(), change_mod_responsive=rz.median(),
            drowsy_vs_responsive_p=st.mannwhitneyu(dz, rz).pvalue))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    thr = json.loads((V2 / 'threshold.json').read_text())['threshold']
    recs = recordings()
    with Pool(n_workers) as pool:
        chi = dict(pool.map(chi_one, [(n, thr) for n in recs['name']]))
    df = recs[['name', 'subject', 'level', 'level_name', 'propofol',
               'group']].copy()
    df['branching_ratio'] = [json.loads((V2 / 'avl' / f'{n}.json')
                                        .read_text())['branching_ratio']
                             for n in df['name']]
    df['susceptibility'] = [chi[n] for n in df['name']]
    df.to_csv(V2 / 'sigma_chi.csv', index=False)
    res = stats(df.drop(columns='name'))
    res.to_csv(V2 / 'stats_sigma_chi.csv', index=False)
    print(f'threshold {thr} SD, bin {BIN_MS} ms')
    print(res.round(4).T.to_string())
