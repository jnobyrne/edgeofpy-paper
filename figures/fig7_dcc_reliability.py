"""Fig 7: reliability of the DCC, from the gallery example
plot_02_dcc_reliability.py (run as is). Writes
output/fig7_dcc_reliability.pdf (+ .png).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from gallery import run_example  # noqa: E402
from style import BLUE, GREY, INK, MUTED, ORANGE, panel_letters, plt  # noqa: E402


def main():
    g = run_example('02_dcc_reliability')
    fig, ax = plt.subplots(1, 4, figsize=(7.5, 2.4),
                           gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9]))

    names = list(g['dcc'])
    labels = ['all (xmin = min)', 'automatic', 'fixed (2, 3)']
    for i, (name, c) in enumerate(zip(names, (GREY, ORANGE, INK))):
        v = g['dcc'][name]
        ax[0].plot(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v,
                   'o', color=c, ms=3.5)
    ax[0].set_xticks(range(3), labels, rotation=20, ha='right')
    ax[0].set(ylabel='DCC', title='Choice of xmin (6 recordings)')

    counts, res = g['counts'], g['results']
    for a, key, lab in ((ax[1], 'dcc', 'DCC'),
                        (ax[2], 'dcc_signed', 'Signed deviation')):
        est = [r[key] for r in res]
        lo, hi = np.array([r[key + '_ci'] for r in res]).T
        a.fill_between(counts, lo, hi, color=GREY, alpha=0.4, lw=0,
                       label='95% CI')
        a.plot(counts, est, 'o-', color=INK, ms=3, lw=1, label='estimate')
        a.axhline(0, color=MUTED, ls='--', lw=0.8)
        a.set(xscale='log', xlabel='Number of avalanches', ylabel=lab)
        a.set_xticks(counts, [str(n) for n in counts])
        a.minorticks_off()
    ax[1].set_title('DCC: biased upward')
    ax[2].set_title('Signed deviation: unbiased')
    ax[1].legend(loc='upper right')

    n = g['n']
    rows = [('A', g['naive_a'], g['matched_a']),
            ('B', g['naive_b'], g['matched_b'])]
    for i, (name, naive, matched) in enumerate(rows):
        ax[3].plot(i - 0.12, naive['dcc'], 'o', color=ORANGE, ms=4,
                   label='all avalanches' if i == 0 else None)
        lo, hi = matched['dcc_ci']
        ax[3].errorbar(i + 0.12, matched['dcc'],
                       yerr=[[matched['dcc'] - lo], [hi - matched['dcc']]],
                       fmt='o', color=BLUE, ms=4, elinewidth=1, capsize=0,
                       label=f'{n} avalanches each' if i == 0 else None)
    ax[3].set_xticks([0, 1], [f"A ({g['naive_a']['n_avalanches']})",
                              f"B ({g['naive_b']['n_avalanches']})"])
    ax[3].set_xlim(-0.5, 1.5)
    ax[3].set(ylabel='DCC', title='Two recordings')
    lo, hi = ax[3].get_ylim()
    ax[3].set_ylim(lo, hi + 0.45 * (hi - lo))
    ax[3].legend(loc='upper center', fontsize=5.5)

    panel_letters(ax, dx=-0.32, dy=1.17)
    fig.tight_layout(w_pad=0.8)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig7_dcc_reliability.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig7_dcc_reliability.png', dpi=200)

    for name, v in g['dcc'].items():
        print(name, np.round(v, 3))
    for c, r in zip(counts, res):
        print(c, 'DCC', round(r['dcc'], 3), np.round(r['dcc_ci'], 3),
              'signed', round(r['dcc_signed'], 3),
              np.round(r['dcc_signed_ci'], 3))
    for name, naive, matched in rows:
        print(name, naive['n_avalanches'], 'naive', round(naive['dcc'], 3),
              f'matched ({n})', round(matched['dcc'], 3),
              np.round(matched['dcc_ci'], 3))


if __name__ == '__main__':
    main()
