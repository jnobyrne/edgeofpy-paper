"""Fig 2: avalanche analysis of a critical branching network, from the
gallery example plot_01_avalanches.py (run as is). Writes
output/fig2_avalanches.pdf (+ .png) and prints the values for the
text.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from gallery import run_example  # noqa: E402
from style import (GREY, INK, MUTED, ORANGE, fit_line, log_pdf, loglog,  # noqa: E402
                   panel_letters, plt)
import edgeofpy as eop  # noqa: E402


def main():
    g = run_example('01_avalanches')
    s, d, res, col = g['sizes'], g['durations'], g['res'], g['collapse']
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6))
    ax = axes.ravel()

    t = np.arange(2000) / g['s_freq']
    ax[0].plot(t, g['events'][:2000], color=INK, lw=0.6)
    ax[0].set(xlabel='Time (s)', ylabel='Active units',
              title='Critical branching network (σ = 1)')

    for a, x, rng, exp, sym, lab in (
            (ax[1], s, res['size_range'], res['tau'], 'τ', 'Size (events)'),
            (ax[2], d, res['dur_range'], res['alpha'], 'α',
             'Duration (bins)')):
        xx, p = log_pdf(x, 35)
        a.plot(xx, p, 'o', color=INK, ms=2.5)
        fit_line(a, xx, p, rng[0], rng[1] or x.max(), exp, color=ORANGE,
                 ls='--', lw=1.2, label=f'{sym} = {exp:.2f}')
        loglog(a)
        a.set(xlabel=lab, ylabel='Probability density')
        a.legend(loc='lower left')
    ax[1].set_title('Avalanche sizes')
    ax[2].set_title('Avalanche durations')

    T = np.unique(d)
    m = np.array([s[d == k].mean() for k in T])
    n = np.array([(d == k).sum() for k in T])
    ok = n >= 5
    ax[3].plot(T[ok], m[ok], 'o', color=INK, ms=2)
    lo = res['dur_range'][0]
    sel = ok & (T >= lo)
    c = np.mean(np.log(m[sel]) - res['third'] * np.log(T[sel]))
    tt = np.array([lo, T[sel].max()], float)
    ax[3].plot(tt, np.exp(c) * tt ** res['third'], color=ORANGE, ls='--',
               lw=1.2, label=f"fitted: {res['third']:.2f}")
    pred = (res['alpha'] - 1) / (res['tau'] - 1)
    ax[3].plot(tt, np.exp(c) * tt ** pred, color=GREY, ls=':', lw=1.2,
               label=f'(α−1)/(τ−1) = {pred:.2f}')
    loglog(ax[3])
    ax[3].set(xlabel='Duration T (bins)', ylabel='Mean size (events)',
              title=f"Scaling relation: DCC = {res['dcc']:.3f}")
    ax[3].legend(loc='upper left')

    b = res['boot']['dcc_signed']
    ax[4].hist(b, bins=30, color=GREY)
    ax[4].axvline(0, color=INK, ls='--', lw=1, label='criticality')
    ax[4].axvline(res['dcc_signed'], color=ORANGE, lw=1.4,
                  label='estimate')
    lo_ci, hi_ci = res['dcc_signed_ci']
    ax[4].set(xlabel='Signed deviation', ylabel='Bootstrap samples',
              title=f'95% CI [{lo_ci:.3f}, {hi_ci:.3f}]')
    ax[4].legend(loc='upper left')

    eop.plot_shape_collapse(col, ax=ax[5])
    cb = fig.axes[-1]  # the colorbar added by plot_shape_collapse
    ticks = [t for t in (3, 5, 10, 20) if col['durations'].min() <= t
             <= col['durations'].max()]
    cb.set_yticks(ticks, [str(t) for t in ticks])
    cb.minorticks_off()
    cb.set_ylabel('Duration T (bins)')
    ax[5].set_ylabel('Mean profile / T^γ')
    ax[5].set_title(f"Shape collapse: γ = {col['gamma']:.2f}")
    ax[5].text(0.03, 0.03, f"DCC (collapse) = {col['dcc_collapse']:.3f}",
               transform=ax[5].transAxes, fontsize=6, color=MUTED)
    for a in ax[1:4]:
        a.minorticks_off()
    panel_letters(ax, dx=-0.27, dy=1.14)
    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig2_avalanches.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig2_avalanches.png', dpi=200)

    print(f"{len(s)} avalanches; tau {res['tau']:.3f} ({res['size_range']}), "
          f"alpha {res['alpha']:.3f} ({res['dur_range']}), third "
          f"{res['third']:.3f}, pred {pred:.3f}")
    print(f"DCC {res['dcc']:.3f} CI {np.round(res['dcc_ci'], 3)}; signed "
          f"{res['dcc_signed']:.3f} CI {np.round(res['dcc_signed_ci'], 3)}; "
          f"xmin range {np.round(res['dcc_xmin_range'], 3)}")
    print(f"gamma {col['gamma']:.3f}, pred {pred - 1:.3f}, dcc_collapse "
          f"{col['dcc_collapse']:.3f}, durations {col['durations'].min()}-"
          f"{col['durations'].max()}; BR "
          f"{eop.branching_ratio(g['events']):.3f}")
    print('PvE sizes', g['fit_s']['PvE'], 'durations', g['fit_d']['PvE'])


if __name__ == '__main__':
    main()
