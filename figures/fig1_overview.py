"""Fig 1: overview of edgeofpy (schematic). Writes
output/fig1_overview.pdf (+ .png). Function names follow the
package's public API (edgeofpy.__all__) at version 1.0.0.
"""
import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TEX_FIG_DIR  # noqa: E402
from style import INK, MUTED, plt  # noqa: E402

MONO = 'DejaVu Sans Mono'
FAMILIES = [
    ('Neuronal avalanches', '#e8f0fb', '#2a78d6',
     ['detect_avalanches', 'fit_powerlaw', 'estimate_dcc',
      'fit_shape_collapse', 'branching_ratio', 'susceptibility',
      'fano_factor', 'avl_repertoire'],
     ['exponents τ, α, third; DCC', 'shape collapse γ',
      'σ, susceptibility χ, Fano factor']),
    ('Edge of chaos', '#fdeee6', '#eb6834',
     ['chaos_pipeline', 'z1_chaos_test', 'schreiber_denoise'],
     ['K: 0 regular, 1 chaotic']),
    ('Stability', '#f1ebfa', '#8e5bd0',
     ['lambda_max', 'd_beta', 'fit_ar', 'ar_kl_rate'],
     ['λ$_{max}$: 1 = edge of instability', 'covariance dispersion',
      'd2: 0 at criticality (time series)']),
    ('Edge of synchrony', '#e7f5ef', '#2a9d6a',
     ['pcf', 'pli', 'ple', 'complex_phase_relationship', 'phase_locking',
      'global_lability'],
     ['order parameter, PCF', 'PLI, PLE', 'GLS']),
    ('Ising models', '#f0f0f2', '#6b6b70',
     ['fit_pmem', 'fit_beta', 'heat_capacity', 'sk_diagram',
      'ht_diagram', 'metropolis'],
     ['fields h, couplings J', 'temperature β, specific heat',
      'phase diagrams']),
]


def box(ax, x, y, w, h, fc, ec, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0,rounding_size=1.2',
                                fc=fc, ec=ec, lw=lw))


def arrow(ax, p0, p1, color=MUTED, ls='-', lw=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=8,
                                 color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}'))


def lines(ax, x, y, items, size=5.6, family=MONO, color=INK, dy=2.15,
          per_line=None):
    """Write items, several per line if per_line is given."""
    if per_line:
        items = [', '.join(items[i:i + per_line])
                 for i in range(0, len(items), per_line)]
    for i, t in enumerate(items):
        ax.text(x, y - i * dy, t, fontsize=size, family=family, color=color,
                va='top')


def main():
    fig = plt.figure(figsize=(7.5, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 62))
    ax.axis('off')

    # column headers
    for x, t in ((13, 'Input'), (49, 'Measures (main functions)'),
                 (87, 'Output')):
        ax.text(x, 60.5, t, ha='center', va='center', fontsize=8,
                fontweight='bold', color=INK)

    # input column
    box(ax, 1, 41, 24, 17, 'white', INK)
    ax.text(2.5, 56.6, 'Data', fontsize=7, fontweight='bold', va='top')
    lines(ax, 2.5, 53.6, ['M/EEG, LFP: array,', 'channels × samples,',
                          'sampling rate (Hz)'], family='DejaVu Sans',
          size=6)
    lines(ax, 2.5, 46.6, ['Spike times:', 'bin_spikes'], size=6,
          family='DejaVu Sans')

    box(ax, 1, 21, 24, 17.5, 'white', INK)
    ax.text(2.5, 37.1, 'Events and surrogates', fontsize=7,
            fontweight='bold', va='top')
    lines(ax, 2.5, 34.1, ['gaussian_threshold', 'binarized_events',
                          'time_bin_events', 'phase_randomize'])
    ax.text(2.5, 25.0, 'durations in seconds;\nthresholds in SD',
            fontsize=5.6, color=MUTED, va='top')

    box(ax, 1, 1.5, 24, 17, '#fff7e0', '#c9a227')
    ax.text(2.5, 17.1, 'Models', fontsize=7, fontweight='bold', va='top')
    ax.text(10.5, 17.0, '(Figs 2–7)', fontsize=5.8,
            color='#9c7c12', va='top')
    lines(ax, 2.5, 14.1, ['models.branching_process',
                          'models.branching_network', 'models.kuramoto',
                          'models.logistic_map', 'models.linear_network',
                          'models.ising_samples'], size=5.4, dy=2.0)

    # families and outputs
    top, h, gap = 58, 10.3, 1.1
    for i, (name, fc, ec, funcs, outs) in enumerate(FAMILIES):
        y = top - i * (h + gap) - h
        box(ax, 30, y, 38, h, fc, ec)
        ax.text(31.5, y + h - 1.2, name, fontsize=7, fontweight='bold',
                color=ec if ec != MUTED else INK, va='top')
        lines(ax, 31.5, y + h - 4.0, funcs, per_line=3 if len(funcs) > 3
              else 3, size=5.5, dy=2.0)
        box(ax, 74, y, 25, h, 'white', ec, lw=0.6)
        lines(ax, 75.5, y + h - 1.5, outs, family='DejaVu Sans', size=6,
              dy=2.1)
        arrow(ax, (68.3, y + h / 2), (73.7, y + h / 2), color=ec)

    # flows from the inputs to the measures
    # a bracket along the measures column: every input feeds every family
    bottom = top - 5 * h - 4 * gap
    ax.plot([28.2, 28.2], [bottom + 0.5, top - 0.5], color=INK, lw=1.0,
            solid_capstyle='round')
    for yy in (bottom + 0.5, top - 0.5):
        ax.plot([28.2, 29.6], [yy, yy], color=INK, lw=1.0)
    arrow(ax, (25.3, 49.5), (28.1, 49.5), color=INK, lw=1.2)
    arrow(ax, (25.3, 29.5), (28.1, 29.5), color=INK, lw=1.2)
    arrow(ax, (25.3, 10), (28.1, 10), color='#c9a227', lw=1.2, ls='--')

    ax.text(49, 0.6, 'Plotting: plot_pdf, plot_shape_collapse, '
            'plot_gaussian_threshold, plot_sk', fontsize=5.6, family=MONO,
            color=MUTED, ha='center', va='bottom')

    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig1_overview.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig1_overview.png', dpi=200)


if __name__ == '__main__':
    main()
