"""Statistics for the propofol analysis.
Writes results/propofol/stats_bin<b>.csv and table_bin<b>.csv.

Usage: python analysis/propofol/stats.py [bin_ms]
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from chennu_io import RESULTS_DIR

MEAS_DIR = RESULTS_DIR / 'measures'
DCC_DIR = RESULTS_DIR / 'dcc'

# name: (expected sign of the slope on propofol, confirmatory)
MEASURES = {
    'chaos_k': (+1, True),
    'ple': (-1, True),
    'pli': (-1, True),
    'branching_ratio': (-1, True),
    'dcc': (0, False),
    'norm_var': (-1, False),
    'susceptibility': (0, False),
    'pcf': (0, False),
    'gls': (0, False),
}
BANDS = ('delta', 'theta', 'alpha', 'beta')


def main_bin():
    return json.loads((RESULTS_DIR / 'bin_check.json').read_text())[
        'chosen_bin_ms']


def table(b):
    dcc = json.loads((DCC_DIR / f'dcc_bin{b}.json').read_text())
    rows = []
    for p in sorted(MEAS_DIR.glob('*.json')):
        r = json.loads(p.read_text())
        a = r['avalanche'][f'bin{b}']
        d = dcc['recordings'][r['name']]
        rows.append(dict(
            subject=r['subject'], level=r['level'],
            level_name=r['level_name'], propofol=r['propofol'],
            group=r['group'], n_epochs=r['n_epochs'],
            n_avalanches=a['n_avalanches'],
            branching_ratio=a['branching_ratio'],
            susceptibility=a['susceptibility'],
            dcc=d['dcc'], dcc_signed=d['dcc_signed'], tau=d['tau'],
            alpha=d['alpha'], third=d['third'],
            dcc_size_decades=d['size_decades'],
            dcc_dur_decades=d['dur_decades'],
            **r['synchrony'], chaos_k=r['chaos_k'], norm_var=r['norm_var'],
            **{f'power_{k}': v for k, v in r['band_power_uv2'].items()}))
    return pd.DataFrame(rows)


def mixed_slope(df, m):
    d = df[['subject', 'propofol', m]].dropna().copy()
    d['y'] = (d[m] - d[m].mean()) / d[m].std()
    d['dose'] = d['propofol'] / 100.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = smf.mixedlm('y ~ dose', d, groups=d['subject']).fit(reml=True)
    return fit.params['dose'], fit.bse['dose'], fit.pvalues['dose']


def rank_biserial(diff):
    diff = diff[diff != 0]
    ranks = st.rankdata(np.abs(diff))
    return (ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum()


def analyse(b):
    df = table(b)
    df.to_csv(RESULTS_DIR / f'table_bin{b}.csv', index=False)
    wide = df.drop(columns='group').pivot(index='subject',
                                          columns='level_name')
    rows = []
    for m, (sign, conf) in MEASURES.items():
        beta, se, p = mixed_slope(df, m)
        x = wide[m]
        rec = st.wilcoxon(x['recovery'], x['baseline'])
        chg = x['moderate'] - x['baseline']
        grp = df.drop_duplicates('subject').set_index('subject')['group']
        dz, rz = chg[grp == 'drowsy'], chg[grp == 'responsive']
        mw = st.mannwhitneyu(dz, rz)
        rows.append(dict(
            measure=m, expected=sign, confirmatory=conf,
            slope_sd_per_100ngml=beta, slope_se=se, p=p,
            **{f'median_{lv}': x[lv].median() for lv in
               ('baseline', 'mild', 'moderate', 'recovery')},
            recovery_vs_baseline_r=rank_biserial(
                (x['recovery'] - x['baseline']).to_numpy()),
            recovery_vs_baseline_p=rec.pvalue,
            change_mod_drowsy=dz.median(), change_mod_responsive=rz.median(),
            drowsy_vs_responsive_p=mw.pvalue))
    res = pd.DataFrame(rows)
    conf = res['confirmatory']
    res.loc[conf, 'p_holm'] = multipletests(res.loc[conf, 'p'],
                                            method='holm')[1]
    res['supported'] = np.where(
        conf, (np.sign(res['slope_sd_per_100ngml']) == res['expected'])
        & (res['p_holm'] < 0.05), np.nan)
    # spectral context
    chg_all = wide.xs('moderate', axis=1, level=1) - wide.xs(
        'baseline', axis=1, level=1)
    for band in ('alpha', 'theta'):
        for m in MEASURES:
            rho, p = st.spearmanr(chg_all[m], chg_all[f'power_{band}'],
                                  nan_policy='omit')
            res.loc[res.measure == m, [f'rho_d{band}', f'p_d{band}']] = (
                rho, p)
    spec = pd.DataFrame([dict(band=k, **dict(zip(
        ('slope_sd_per_100ngml', 'slope_se', 'p'),
        mixed_slope(df, f'power_{k}'))),
        **{f'median_{lv}': wide[f'power_{k}'][lv].median() for lv in
           ('baseline', 'mild', 'moderate', 'recovery')}) for k in BANDS])
    res.to_csv(RESULTS_DIR / f'stats_bin{b}.csv', index=False)
    spec.to_csv(RESULTS_DIR / 'spectral.csv', index=False)
    return res, spec


if __name__ == '__main__':
    b = int(sys.argv[1]) if len(sys.argv) > 1 else main_bin()
    pd.set_option('display.width', 220)
    res, spec = analyse(b)
    print(f'bin {b} ms')
    print(res[['measure', 'expected', 'confirmatory', 'slope_sd_per_100ngml',
               'p', 'p_holm', 'supported', 'recovery_vs_baseline_p',
               'drowsy_vs_responsive_p']].round(4).to_string(index=False))
    print(spec.round(4).to_string(index=False))
