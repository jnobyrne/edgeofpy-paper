"""Fig 9: criticality measures across propofol sedation (Chennu et al. 2016).

Reads results/propofol (run_all.sh; avalanches_v2.py with tol 2 and 1.5)
and writes output/fig9_propofol.pdf (+ .png preview).
A-D: avalanches with the Gaussian threshold and 16-ms bins, by sedation
level. E-L: measures per subject and level. The application is presented
as a demonstration: uncorrected p.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, TEX_FIG_DIR  # noqa: E402
from style import fit_line, log_pdf, loglog  # noqa: E402

RES = RESULTS_DIR / 'propofol'
BIN = json.loads((RES / 'bin_check.json').read_text())['chosen_bin_ms']
LEVELS = ['baseline', 'mild', 'moderate', 'recovery']
LEVEL_LABELS = ['Base', 'Mild', 'Mod', 'Rec']
INK, MUTED, GRID, GREY = '#1d1d1f', '#6b6b70', '#d9d9de', '#9a9aa0'
GROUP_COLORS = {'responsive': '#2a78d6', 'drowsy': '#eb6834'}
# sedation levels (A-D): distinct from the subject-group colours of E-L
LEVEL_COLORS = dict(zip(LEVELS, ['#1d1d1f', '#b39ddb', '#5e35b1',
                                 '#2a9d6a']))

# measure: (panel title, y label)
PANELS = [
    ('chaos_k', 'Chaos K (< 4 Hz)', 'K'),
    ('ple', 'PLE (alpha)', 'PLE'),
    ('pli', 'PLI (alpha)', 'PLI'),
    ('branching_ratio', 'Branching ratio', 'σ'),
    ('pcf', 'PCF (alpha)', 'PCF'),
    ('gls', 'GLS (alpha)', 'GLS'),
    ('norm_var', 'Covariance dispersion', 'Normalized dispersion'),
    ('susceptibility', 'Susceptibility', 'χ'),
]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5,
    'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.6, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.labelcolor': INK, 'text.color': INK, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 6})


def p_text(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


# ------------------------------------------------------------ A-D: avalanches
def by_level(folder):
    # recording names and levels; from the results, so that the figure does
    # not need the raw data
    recs = pd.read_csv(RES / 'v2' / 'sigma_chi.csv', dtype={'subject': str})
    out = {}
    for lv in LEVELS:
        names = recs[recs.level_name == lv]['name']
        z = [np.load(RES / folder / 'avl' / f'{n}.npz') for n in names]
        out[lv] = (np.concatenate([a['sizes'] for a in z]),
                   np.concatenate([a['durs'] for a in z]))
    return out


def local_slopes(d, t_max):
    cnt = np.array([(d == t).sum() for t in range(1, t_max + 2)], float)
    t = np.arange(1, t_max + 1)
    ok = (cnt[:-1] >= 100) & (cnt[1:] >= 100)
    slope = np.log(cnt[:-1] / cnt[1:]) / np.log((t + 1) / t)
    return np.sqrt(t * (t + 1))[ok], slope[ok]


def avalanche_row(ax):
    v2 = by_level('v2')
    ranges = json.loads((RES / 'v2' / 'ranges.json').read_text())
    group = json.loads((RES / 'v2' / 'group.json').read_text())
    tstat = pd.read_csv(RES / 'v2' / 'stats.csv').set_index('measure').loc[
        'tau']
    thr = json.loads((RES / 'v2' / 'threshold.json').read_text())
    t_max = ranges['dur_range'][1]
    size_max = ranges['size_range'][1]

    for lv, lab in zip(LEVELS, LEVEL_LABELS):
        s, d = v2[lv]
        x, p = log_pdf(s, 40)
        ax[0].plot(x, p, color=LEVEL_COLORS[lv], lw=1.1)
        x, p = log_pdf(d, 18)
        ax[1].plot(x, p, color=LEVEL_COLORS[lv], lw=1.1, marker='o', ms=2,
                   label=lab)
        T = np.unique(d)
        n = np.array([(d == t).sum() for t in T])
        m = np.array([s[d == t].mean() for t in T])
        ok = n >= 10
        ax[3].plot(T[ok], m[ok], color=LEVEL_COLORS[lv], lw=1.1, marker='o',
                   ms=2)

    # A: sizes, pooled fit, and tau by level in an inset
    s_all = np.concatenate([v2[lv][0] for lv in LEVELS])
    x, p = log_pdf(s_all, 40)
    fit_line(ax[0], x, p, 1, size_max, ranges['pooled']['tau'], color=GREY,
             ls='--', lw=1, label=f"τ = {ranges['pooled']['tau']:.2f}\n"
             f"(1–{size_max})")
    ax[0].axvline(91, color=GRID, lw=0.8, zorder=0)
    loglog(ax[0])
    ax[0].set(xlabel='Size (events)', ylabel='Probability density',
              title='Sizes', ylim=(1e-7, 3), xlim=(0.7, 4e3))
    ax[0].legend(loc='lower left', handlelength=1.4)
    ins = ax[0].inset_axes([0.66, 0.58, 0.32, 0.32])
    pt, ci = group['point'], group['ci95']['tau']
    for i, lv in enumerate(LEVELS):
        lo, hi = ci[lv]
        ins.plot([i, i], [lo, hi], color=LEVEL_COLORS[lv], lw=1.2)
        ins.plot(i, pt[lv]['tau'], 'o', color=LEVEL_COLORS[lv], ms=3.5,
                 mec='white', mew=0.6)
    ins.set_xticks(range(4), LEVEL_LABELS, fontsize=4.5, rotation=90)
    ins.tick_params(axis='y', labelsize=5, length=2)
    ins.tick_params(axis='x', length=0)
    ins.set_xlim(-0.5, 3.5)
    ins.set_title(f"τ by level\nβ = {tstat['slope_sd_per_100ngml']:+.3f}, "
                  f"{p_text(tstat['p'])}", fontsize=5, color=MUTED, pad=2)
    for sp in ('left', 'bottom'):
        ins.spines[sp].set_linewidth(0.5)

    # B: durations
    loglog(ax[1])
    ax[1].set(xlabel='Duration (bins)', ylabel='Probability density',
              title='Durations')
    ax[1].legend(loc='upper right', handlelength=1.4, title='Level',
                 title_fontsize=6)

    # C: local slope of the duration distribution, tol 2 and 1.5
    for folder, c in (('v2', INK), ('v2_tol1.5', GREY)):
        t = json.loads((RES / folder / 'threshold.json').read_text())
        d = np.concatenate([v[1] for v in by_level(folder).values()])
        xs, sl = local_slopes(d, 6)
        ax[2].plot(xs, sl, 'o-', color=c, ms=3, lw=1,
                   label=f"tol {t['tol']:g} ({t['threshold']:g} SD)")
    ax[2].axhline(2, color=MUTED, lw=0.6, ls=':')
    ax[2].text(6.4, 2.05, 'mean field', ha='right', va='bottom',
               fontsize=5.5, color=MUTED)
    ax[2].set_xscale('log')
    t = np.arange(1, 7)
    ax[2].set_xticks(np.sqrt(t * (t + 1)), [f'{a}–{a + 1}' for a in t],
                     rotation=90)
    ax[2].minorticks_off()
    ax[2].set(xlabel='Durations compared (bins)', ylabel='Local slope of P(T)',
              title='Durations: local slope', ylim=(1.5, 5.5))
    ax[2].legend(loc='upper left')

    # D: mean size against duration
    third = ranges['pooled']['third']
    T = np.arange(1, t_max + 1)
    d_all = np.concatenate([v2[lv][1] for lv in LEVELS])
    m1 = s_all[d_all == 1].mean()
    ax[3].plot(T, m1 * T ** third, color=GREY, ls='--', lw=1,
               label=f'third exponent {third:.2f}')
    pred = (ranges['pooled']['alpha'] - 1) / (ranges['pooled']['tau'] - 1)
    ax[3].plot(T[:6], m1 * T[:6] ** pred, color=MUTED, ls=':', lw=1,
               label=f'(α−1)/(τ−1) = {pred:.1f}')
    loglog(ax[3])
    ax[3].set(xlabel='Duration (bins)', ylabel='Mean size (events)',
              title='Mean size vs duration')
    ax[3].legend(loc='upper left')
    for a in (ax[0], ax[1], ax[3]):
        a.minorticks_off()
    return thr


# ------------------------------------------------- E-L: measures per subject
def subject_lines(ax, wide, group):
    x = np.arange(4)
    for subj, row in wide.iterrows():
        ax.plot(x, row.to_numpy(), color=GROUP_COLORS[group[subj]], lw=0.6,
                alpha=0.45, zorder=1)
    med = wide.median()
    ax.plot(x, med.to_numpy(), color=INK, lw=2, zorder=3,
            solid_capstyle='round')
    ax.scatter(x, med.to_numpy(), s=16, color=INK, zorder=4,
               edgecolor='white', linewidth=1)
    ax.set_xticks(x, LEVEL_LABELS)
    ax.set_xlim(-0.25, 3.25)


def annotate(ax, text, room=0.22):
    ax.text(0.02, 0.98, text, transform=ax.transAxes, ha='left', va='top',
            fontsize=6, color=MUTED,
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + room * (hi - lo))  # room for the annotation


def level_panel(ax, df, stats, measure, title, ylabel):
    wide = df.pivot(index='subject', columns='level_name', values=measure)[
        LEVELS]
    group = df.drop_duplicates('subject').set_index('subject')['group']
    subject_lines(ax, wide, group)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left')
    s = stats.set_index('measure').loc[measure]
    annotate(ax, f"β = {s['slope_sd_per_100ngml']:+.3f}, {p_text(s['p'])}")


def main():
    df = pd.read_csv(RES / f'table_bin{BIN}.csv', dtype={'subject': str})
    stats = pd.read_csv(RES / f'stats_bin{BIN}.csv')
    # sigma and chi with the avalanche settings of A-D (2.8 SD, 16 ms;
    # analysis/propofol/sigma_chi_v2.py), not the 2-SD, 12-ms ones
    v2 = pd.read_csv(RES / 'v2' / 'sigma_chi.csv', dtype={'subject': str})
    cols = ['branching_ratio', 'susceptibility']
    df = df.drop(columns=cols).merge(
        v2[['subject', 'level_name'] + cols], on=['subject', 'level_name'],
        how='left', validate='one_to_one')
    assert df[cols].notna().all().all()
    stats = pd.concat([stats[~stats.measure.isin(cols)],
                       pd.read_csv(RES / 'v2' / 'stats_sigma_chi.csv')])
    fig, axes = plt.subplots(3, 4, figsize=(7.5, 6.9))
    axes = axes.ravel()
    avalanche_row(axes[:4])
    for ax, (m, title, ylab) in zip(axes[4:], PANELS):
        level_panel(ax, df, stats, m, title, ylab)

    for i, ax in enumerate(axes):
        ax.text(-0.28 if i % 4 == 0 else -0.22, 1.12, 'ABCDEFGHIJKL'[i],
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                va='top')
    handles = [plt.Line2D([], [], color=c, lw=1.2, alpha=0.7,
                          label=f'{g.capitalize()} subject (n = '
                          f'{(df.drop_duplicates("subject")["group"] == g).sum()})')
               for g, c in GROUP_COLORS.items()]
    handles.append(plt.Line2D([], [], color=INK, lw=2, marker='o', ms=4,
                              label='Median over subjects'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.6, w_pad=1.2)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig9_propofol.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig9_propofol.png', dpi=200)
    print('wrote', TEX_FIG_DIR / 'fig9_propofol.pdf')


if __name__ == '__main__':
    main()
