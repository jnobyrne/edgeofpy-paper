"""Shared style and helpers for the supplementary figures."""
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = '#1d1d1f', '#6b6b70', '#d9d9de'
ORANGE, BLUE, GREEN, GREY = '#eb6834', '#2a78d6', '#2a9d6a', '#9a9aa0'
LEVELS = ['baseline', 'mild', 'moderate', 'recovery']
LEVEL_LABELS = ['Base', 'Mild', 'Mod', 'Rec']
LEVEL_COLORS = dict(zip(LEVELS, [INK, BLUE, ORANGE, GREEN]))

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5,
    'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.6, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
    'pdf.fonttype': 42, 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False,
    'legend.fontsize': 6})


def log_pdf(x, n=40):
    """Probability density in logarithmic bins (bin centres, density)."""
    x = np.asarray(x)
    edges = np.unique(np.round(np.logspace(0, np.log10(x.max() + 1), n)))
    h, _ = np.histogram(x, bins=edges)
    p = h / (len(x) * np.diff(edges))
    p[h == 0] = np.nan
    return np.sqrt(edges[:-1] * edges[1:]), p


def fit_line(ax, x, p, lo, hi, slope, **kw):
    """Power law with the given slope from lo to hi, through the data at lo."""
    lo, hi = float(lo), float(hi)
    ok = np.isfinite(p)
    i = np.argmin(np.abs(np.log(x[ok]) - np.log(max(lo, x[ok][0]))))
    x0, p0 = x[ok][i], p[ok][i]
    xs = np.array([lo, hi])
    ax.plot(xs, p0 * (xs / x0) ** -slope, **kw)


def loglog(ax):
    ax.set_xscale('log')
    ax.set_yscale('log')


def panel_letters(axes, dx=-0.24, dy=1.12):
    for i, ax in enumerate(axes):
        ax.text(dx, dy, 'ABCDEFGHIJKL'[i], transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='top')


def p_text(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
