"""Fig 5: edge-of-synchrony measures in the Kuramoto model, from the
gallery example plot_06_synchrony.py (run as is). Writes
output/fig5_synchrony.pdf (+ .png).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from gallery import run_example  # noqa: E402
from style import GREY, INK, ORANGE, panel_letters, plt  # noqa: E402


def main():
    g = run_example('06_synchrony')
    k, res = g['rel_coupling'], g['results']
    panels = [('Order parameter', [('order parameter', INK, None)]),
              ('PCF', [('PCF', INK, 'N = 64'),
                       ('PCF, 2048 oscillators', ORANGE, 'N = 2048')]),
              ('PLI', [('PLI', INK, None)]), ('PLE', [('PLE', INK, None)]),
              ('GLS (mean)', [('GLS', INK, None)])]
    fig, axes = plt.subplots(1, 5, figsize=(7.5, 2.2))
    for ax, (title, keys) in zip(axes, panels):
        for key, c, lab in keys:
            v = res[key]
            ax.errorbar(k, v.mean(1), v.std(1) / np.sqrt(v.shape[1]),
                        fmt='o-', color=c, ms=2.5, lw=1, elinewidth=0.8,
                        capsize=0, label=lab)
        ax.axvline(1, color=GREY, lw=0.8, zorder=0)
        ax.set(xlabel='Coupling K / K$_c$', title=title)
        ax.set_xticks([0.5, 1.0, 1.5])
    axes[1].legend(loc='upper left', fontsize=4.8, handlelength=1.0,
                   borderaxespad=0.2)
    lo, hi = axes[1].get_ylim()
    axes[1].set_ylim(lo, hi * 1.25)
    panel_letters(axes, dx=-0.3, dy=1.2)
    fig.tight_layout(w_pad=0.6)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig5_synchrony.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig5_synchrony.png', dpi=200)
    for key in res:
        m = res[key].mean(1)
        print(f'{key}: peak at K/Kc = {k[np.argmax(m)]:.1f}; values',
              np.round(m, 3).tolist())


if __name__ == '__main__':
    main()
