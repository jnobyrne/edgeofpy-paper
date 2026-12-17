"""Fig 3: avalanche measures across the critical point of a branching
network, from the gallery example plot_03_criticality_sweep.py (run as
is). Writes output/fig3_criticality_sweep.pdf (+ .png) and prints the
values for the text.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from gallery import run_example  # noqa: E402
from style import (BLUE, GREEN, GREY, INK, MUTED, ORANGE, log_pdf,  # noqa: E402
                   loglog, panel_letters, plt)


def main():
    g = run_example('03_criticality_sweep')
    sims, rows, sigmas = g['sims'], g['rows'], np.array(g['sigmas'])
    col = g['column']
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6))
    # E: onset of sustained activity, next to the branching ratio; F: fluctuations
    ax = axes.ravel()[[0, 1, 2, 3, 5, 4]]

    for sigma, c in ((0.9, BLUE), (1.0, INK), (1.05, ORANGE)):
        x, p = log_pdf(sims[sigma]['sizes'], 30)
        ax[0].plot(x, p, 'o-', color=c, ms=2, lw=0.8, label=f'σ = {sigma}')
    loglog(ax[0])
    ax[0].minorticks_off()
    ax[0].set(xlabel='Size (events)', ylabel='Probability density',
              title='Avalanche sizes')
    ax[0].legend(loc='lower left')

    for key, c, lab in (('tau', INK, 'τ'), ('alpha', ORANGE, 'α'),
                        ('third', BLUE, 'third')):
        ax[1].plot(sigmas, col(key), 'o-', color=c, ms=3, lw=1, label=lab)
    ax[1].axhline(1.5, color=INK, ls=':', lw=0.7)
    ax[1].axhline(2.0, color=ORANGE, ls=':', lw=0.7)
    ax[1].set(ylabel='Exponent', title='Exponents (dotted: mean field)')
    ax[1].legend(loc='upper right')

    ci = [r for r in rows if 'dcc_signed_ci' in r]
    lo, hi = np.array([r['dcc_signed_ci'] for r in ci]).T
    ax[2].fill_between([r['sigma'] for r in ci], lo, hi, color=GREY,
                       alpha=0.4, lw=0, label='95% CI')
    ax[2].plot(sigmas, col('dcc_signed'), 'o-', color=INK, ms=3, lw=1,
               label='signed deviation')
    ax[2].axhline(0, color=MUTED, ls='--', lw=0.8)
    ax[2].set(ylabel='(α−1)/(τ−1) − third', title='Deviation from criticality')
    ax[2].legend(loc='lower left')

    ax[3].plot(sigmas, col('branching ratio'), 'o-', color=INK, ms=3, lw=1,
               label='estimated')
    ax[3].plot(sigmas, sigmas, '--', color=MUTED, lw=0.8, label='σ')
    ax[3].set(ylabel='Branching ratio', title='Branching ratio')
    ax[3].legend(loc='upper left')

    ax[4].semilogy(sigmas, col('susceptibility'), 'o-', color=INK, ms=3,
                   lw=1, label='susceptibility')
    ax[4].semilogy(sigmas, col('fano'), 's-', color=GREEN, ms=3, lw=1,
                   label='Fano factor\n(100 ms)')
    ax[4].set(title='Fluctuations')
    ax[4].legend(loc='center left')

    silent = np.array([np.mean(sims[s]['events'] == 0) for s in sigmas])
    ax[5].plot(sigmas, silent, 'o-', color=INK, ms=3, lw=1)
    ax[5].set(ylabel='Fraction of time silent',
              title='Onset of sustained activity', ylim=(-0.03, 1.03))

    for a in ax:
        a.axvline(1, color=GREY, lw=0.8, zorder=0)
    for a in ax[1:]:
        a.set_xlabel('Branching parameter σ')
    panel_letters(axes.ravel(), dx=-0.27, dy=1.14)
    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig3_criticality_sweep.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig3_criticality_sweep.png', dpi=200)

    for r in rows:
        extra = (f" tau {r['tau']:.2f} alpha {r['alpha']:.2f} third "
                 f"{r['third']:.2f} signed {r['dcc_signed']:+.3f} CI "
                 f"{np.round(r['dcc_signed_ci'], 3)}" if 'tau' in r else '')
        print(f"sigma {r['sigma']:.3f}: BR {r['branching ratio']:.3f} chi "
              f"{r['susceptibility']:.3g} fano {r['fano']:.3g}{extra}")


if __name__ == '__main__':
    main()
