"""Fig 6: Ising (pairwise maximum-entropy) model fitting and phase diagrams,
from the gallery example plot_05_ising.py (run as is). Writes
output/fig6_ising.pdf (+ .png).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from gallery import run_example  # noqa: E402
from style import INK, MUTED, ORANGE, panel_letters, plt  # noqa: E402
import edgeofpy as eop  # noqa: E402


def main():
    g = run_example('05_ising')
    N, pairs = g['N'], g['pairs']
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.9))
    ax = axes.ravel()

    for a, true, fit, name in ((ax[0], g['h_true'], g['h_fit'], 'h'),
                               (ax[1], g['J_true'][pairs], g['J_fit'][pairs],
                                'J')):
        lims = [min(true.min(), fit.min()), max(true.max(), fit.max())]
        a.plot(lims, lims, '--', color=MUTED, lw=0.8)
        a.plot(true, fit, 'o', color=INK, ms=2.5, alpha=0.6, mew=0)
        r = np.corrcoef(true, fit)[0, 1]
        a.set(xlabel=f'True {name}', ylabel=f'Fitted {name}',
              title=f'{"Fields" if name == "h" else "Couplings"}: '
                    f'r = {r:.3f}')
        a.set_aspect('equal', adjustable='datalim')

    ax[2].plot(g['betas'], g['spec_heat'], 'o-', color=INK, ms=3, lw=1)
    ax[2].axvline(1, color=MUTED, lw=0.8, label='data\n(β = 1)')
    ax[2].axvline(g['beta_sk'], color=ORANGE, ls='--', lw=1,
                  label='SK transition,\ninfinite N')
    ax[2].set(xlabel='Inverse temperature β', ylabel='Specific heat',
              title='Specific heat of the fitted model')
    ax[2].legend(loc='lower right')

    mu, sd = g['mu_values'], g['std_values']
    std_line = np.linspace(1 / np.sqrt(N), sd[-1])
    for a, value, title in ((ax[3], np.abs(g['m']), 'Magnetization |m|'),
                            (ax[4], g['q'], 'Spin-glass order q'),
                            (ax[5], np.log10(g['chi_sg']),
                             'Spin-glass susceptibility (log$_{10}$)')):
        eop.plot_sk(value, mu, sd, J=g['J_fit'], title=title, ax=a)
        a.plot([1 / N, 1 / N], [sd[0] - 0.03, 1 / np.sqrt(N)], 'w--', lw=1)
        a.plot([mu[0] - 0.01, 1 / N], [1 / np.sqrt(N)] * 2, 'w--', lw=1)
        a.plot(std_line / np.sqrt(N), std_line, 'w:', lw=1.4)
        a.set_title(title, fontsize=7.5)
    panel_letters(ax, dx=-0.3, dy=1.16)
    fig.tight_layout(h_pad=1.6, w_pad=0.8)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig6_ising.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig6_ising.png', dpi=200)
    print('r h', round(np.corrcoef(g['h_true'], g['h_fit'])[0, 1], 3),
          'r J', round(np.corrcoef(g['J_true'][pairs],
                                   g['J_fit'][pairs])[0, 1], 3))
    print('specific heat peak at beta', g['betas'][np.argmax(g['spec_heat'])],
          'SK', round(g['beta_sk'], 2))


if __name__ == '__main__':
    main()
