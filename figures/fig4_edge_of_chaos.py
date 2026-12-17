"""Fig 4: edge-of-chaos and stability measures, from the gallery examples
plot_04_edge_of_chaos.py and plot_07_distance_to_criticality.py (run as
is). Requires edgeofpy >= 0.4.0 (d_beta).
Writes output/fig4_edge_of_chaos.pdf (+ .png).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from gallery import run_example  # noqa: E402
from style import GREEN, GREY, INK, MUTED, ORANGE, plt  # noqa: E402


def main():
    g = run_example('04_edge_of_chaos')
    g7 = run_example('07_distance_to_criticality')
    fig = plt.figure(figsize=(7.5, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.3)
    left = gs[0].subgridspec(3, 1, hspace=0.42)
    right = gs[1].subgridspec(2, 1, height_ratios=[1.45, 1], hspace=0.45)
    a0 = fig.add_subplot(left[0])
    a1 = fig.add_subplot(left[1], sharex=a0)
    a2 = fig.add_subplot(left[2], sharex=a0)
    a3 = fig.add_subplot(right[0])
    a4 = fig.add_subplot(right[1])

    a0.plot(g['r_dense'], g['x_dense'], ',', color=INK, alpha=0.3,
            rasterized=True)
    a0.set(ylabel='x', title='Logistic map: bifurcation diagram')
    a1.plot(g['rs'], g['K'], 'o-', color=INK, ms=2.5, lw=0.8)
    a1.axhline(0.5, color=GREY, lw=0.6, ls=':')
    a1.set(ylabel='K', title='0–1 test for chaos')
    a2.plot(g['rs'], g['lyapunov'], 'o-', color=ORANGE, ms=2.5, lw=0.8)
    a2.axhline(0, color=MUTED, lw=0.6)
    a2.set(xlabel='r', ylabel='λ', title='Lyapunov exponent (exact)')
    for a in (a0, a1):
        plt.setp(a.get_xticklabels(), visible=False)

    truths = g['truths']
    a3.plot([0, 1], [0, 1], '--', color=MUTED, lw=0.8, label='identity')
    short = {'corrected, 20 of 100 units recorded': '20 of 100 units, corrected'}
    for (label, vals), c, mk in zip(g['est'].items(), (INK, GREY, GREEN),
                                    'osd'):
        a3.plot(truths, vals, mk + '-', color=c, ms=3, lw=1,
                label=short.get(label, label))
    a3.set(xlabel='True λ$_{max}$', ylabel='Estimated λ$_{max}$',
           xlim=(0, 1.02), ylim=(0, 1.02),
           title='λ$_{max}$ of linear networks (100 units)')
    a3.legend(loc='upper left', fontsize=5.5)

    # E: distance to criticality d2 (example 07)
    res = g7['res']
    a4.errorbar(g7['sigmas'], [r['d'] for r in res],
                [r['d_se'] for r in res], fmt='o-', color=INK, ms=3, lw=1,
                elinewidth=0.8, capsize=0)
    a4.axvline(1, color=GREY, lw=0.8, zorder=0)
    a4.set(xlabel='Branching parameter σ', ylabel='d2 (bits per step)',
           title='d2: branching network')

    for a, l, dx, dy in ((a0, 'A', -0.12, 1.2), (a1, 'B', -0.12, 1.2),
                         (a2, 'C', -0.12, 1.2), (a3, 'D', -0.25, 1.12),
                         (a4, 'E', -0.25, 1.2)):
        a.text(dx, dy, l, transform=a.transAxes, fontsize=10,
               fontweight='bold', va='top')
    fig.subplots_adjust(left=0.08, right=0.97, top=0.94, bottom=0.09)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig4_edge_of_chaos.pdf', dpi=300)
    fig.savefig(TEX_FIG_DIR / 'fig4_edge_of_chaos.png', dpi=200)

    agree = np.mean((g['K'] > 0.5) == (g['lyapunov'] > 0))
    print(f'agreement {agree:.3f} of {len(g["rs"])} r values; disagreements',
          np.round(g['rs'][(g['K'] > 0.5) != (g['lyapunov'] > 0)], 2))
    for i, lam in enumerate(truths):
        print(lam, {k: round(v[i], 2) for k, v in g['est'].items()})


if __name__ == '__main__':
    main()
