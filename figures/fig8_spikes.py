"""Figure: avalanches and covariance dispersion in spontaneous spiking
(Stringer et al. 2019). Reads results/spikes/main_<mouse>.json and
main_<mouse>_avl.npz (analysis/spikes/main.py); writes
output/fig8_spikes.pdf (+ .png preview).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RESULTS_DIR, TEX_FIG_DIR  # noqa: E402

RES = RESULTS_DIR / 'spikes'
MICE = ('Krebs', 'Waksman', 'Robbins')
MAIN_MOUSE = 'Robbins'
MAIN_BIN = '2ms'
BINS = ('1ms', '2ms', '5ms', '10ms')
INK, MUTED, GRID = '#1d1d1f', '#6b6b70', '#d9d9de'
CONV = '#9a9aa0'
MOUSE_COL = dict(zip(MICE, ['#2a78d6', '#eb6834', '#2a9d6a']))

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5,
    'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.6, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
    'pdf.fonttype': 42, 'axes.spines.top': False,
    'axes.spines.right': False})


def log_pdf(x, n=45):
    edges = np.unique(np.round(np.logspace(0, np.log10(x.max() + 1), n)))
    h, _ = np.histogram(x, bins=edges)
    p = h / (len(x) * np.diff(edges))
    p[h == 0] = np.nan
    return np.sqrt(edges[:-1] * edges[1:]), p


def fit_line(ax, x, p, lo, hi, slope, **kw):  # noqa: D103
    lo, hi = float(lo), float(hi)
    i = np.nanargmin(np.abs(np.log(x) - np.log(lo)))
    xs = np.array([lo, hi])
    ax.plot(xs, p[i] * (xs / x[i]) ** -slope, **kw)


def loglog(ax):
    ax.set_xscale('log')
    ax.set_yscale('log')


def main():
    res = {m: json.loads((RES / f'main_{m}.json').read_text()) for m in MICE}
    z = np.load(RES / f'main_{MAIN_MOUSE}_avl.npz')
    r = res[MAIN_MOUSE]['avalanches'][MAIN_BIN]
    rc = res[MAIN_MOUSE]['avalanches']['mean_isi']
    fig = plt.figure(figsize=(7.5, 6.9))
    gs = fig.add_gridspec(3, 4)
    ax = [fig.add_subplot(gs[r, c]) for r in (0, 1) for c in range(4)]
    ax_i = fig.add_subplot(gs[2, 0:2])
    ax_j = fig.add_subplot(gs[2, 2])
    ax_k = fig.add_subplot(gs[2, 3])
    fit_kw = dict(color='#eb6834', ls='--', lw=1)

    # A: sizes
    s, d = z[f'sizes_{MAIN_BIN}'], z[f'durs_{MAIN_BIN}']
    sc, dc = z['sizes_mean_isi'], z['durs_mean_isi']
    x, p = log_pdf(sc)
    ax[0].plot(x, p, color=CONV, lw=1.2, label='no thr., '
               f"{rc['bin_ms']:.2f} ms")
    x, p = log_pdf(s)
    ax[0].plot(x, p, color=INK, lw=1.4, label=f"thr., {MAIN_BIN.replace('ms', ' ms')}")
    fit_line(ax[0], x, p, r['size_range'][0], r['size_range'][1] or s.max(),
             r['tau'], label=f"τ = {r['tau']:.2f}", **fit_kw)
    loglog(ax[0])
    ax[0].set(xlabel='Size (spikes)', ylabel='Probability density',
              title='Avalanche sizes')
    ax[0].legend(frameon=False, fontsize=5.5, loc='upper right',
                 alignment='right', markerfirst=False, borderaxespad=0.2,
                 handlelength=1.5)

    # B: durations
    x, p = log_pdf(dc, 30)
    ax[1].plot(x, p, color=CONV, lw=1.2)
    x, p = log_pdf(d, 30)
    ax[1].plot(x, p, color=INK, lw=1.4)
    fit_line(ax[1], x, p, r['dur_range'][0], r['dur_range'][1] or d.max(),
             r['alpha'], label=f"α = {r['alpha']:.2f}", **fit_kw)
    loglog(ax[1])
    ax[1].set(xlabel='Duration (bins)', ylabel='Probability density',
              title='Avalanche durations')
    ax[1].legend(frameon=False, fontsize=5.5, loc='upper right',
                 alignment='right', markerfirst=False, borderaxespad=0.2,
                 handlelength=1.5)

    # C: mean size vs duration
    T = np.unique(d)
    n = np.array([(d == t).sum() for t in T])
    m = np.array([s[d == t].mean() for t in T])
    ok = n >= 10
    ax[2].plot(T[ok], m[ok], 'o', ms=1.5, color=INK)
    pred = (r['alpha'] - 1) / (r['tau'] - 1)
    xt = T[ok][[0, -1]].astype(float)
    ax[2].plot(xt, m[ok][0] * (xt / xt[0]) ** pred,
               label=f'(α−1)/(τ−1) = {pred:.2f}', **fit_kw)
    loglog(ax[2])
    ax[2].set(xlabel='Duration (bins)', ylabel='Mean size (spikes)',
              title=f"DCC = {r['dcc']:.2f}")
    ax[2].legend(frameon=False, fontsize=5.5, loc='upper left')

    # D: shape collapse; a log-spaced subset of the durations used
    profs = {int(k.split('T')[-1]): z[k] for k in z.files
             if k.startswith(f'profile_{MAIN_BIN}_T')}
    Ts_all = sorted(profs)
    pick = np.unique(np.round(np.geomspace(Ts_all[0], Ts_all[-1], 8)))
    Ts = [min(Ts_all, key=lambda t: abs(t - q)) for q in pick]
    Ts = sorted(set(Ts))
    xi = np.linspace(0, 1, 200)
    norm = matplotlib.colors.LogNorm(Ts[0], Ts[-1])
    cmap = plt.cm.viridis
    for t in Ts[::-1]:  # long (noisy) durations underneath
        y = np.interp(xi, np.linspace(0, 1, t), profs[t]) / t ** r['gamma']
        ax[3].plot(xi, y, color=cmap(0.9 * norm(t)), lw=0.9, alpha=0.75)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=matplotlib.colors
                               .ListedColormap(cmap(np.linspace(0, 0.9,
                                                                256))))
    cb = fig.colorbar(sm, ax=ax[3], fraction=0.06, pad=0.03)
    cb.set_label('Duration T (bins)', fontsize=6)
    ticks = [t for t in (3, 10, 30, 100) if Ts[0] <= t <= Ts[-1]]
    cb.set_ticks(ticks + [Ts[-1]], labels=[str(t) for t in ticks + [Ts[-1]]])
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)
    ax[3].set(xlabel='t / T', ylabel='Profile / T^γ',
              title=f"Collapse: γ = {r['gamma']:.2f}")
    ax[3].text(0.02, 0.02, f"DCC (collapse) = {r['dcc_collapse']:.2f}",
               transform=ax[3].transAxes, fontsize=5.5, color=MUTED,
               va='bottom')

    # E-G: across mice and avalanche definitions
    xb = np.arange(len(BINS))
    xn = -1.0
    for mouse in MICE:
        a = res[mouse]['avalanches']
        c = MOUSE_COL[mouse]
        ax[4].plot(xb, [a[b]['dcc'] for b in BINS], 'o-', color=c, ms=3,
                   lw=1, label=mouse)
        ax[4].plot([xn], [a['mean_isi']['dcc']], 'o', color=c, ms=3,
                   mfc='white')
        ax[5].plot(xb, [a[b]['tau'] for b in BINS], 'o-', color=c, ms=3,
                   lw=1)
        ax[5].plot(xb, [a[b]['alpha'] for b in BINS], 's--', color=c, ms=3,
                   lw=1)
        ax[5].plot([xn], [a['mean_isi']['tau']], 'o', color=c, ms=3,
                   mfc='white')
        ax[5].plot([xn], [a['mean_isi']['alpha']], 's', color=c, ms=3,
                   mfc='white')
        ax[6].plot(xb, [a[b]['size_decades'] for b in BINS], 'o-', color=c,
                   ms=3, lw=1)
        ax[6].plot([xn], [a['mean_isi']['size_decades']], 'o', color=c,
                   ms=3, mfc='white')
    for i in (4, 5, 6):
        ax[i].set_xticks([xn, *xb], ['no\nthr.', *[b.replace('ms', '')
                                                   for b in BINS]])
        ax[i].axvline(-0.5, color=GRID, lw=0.8)
        ax[i].set_xlabel('Bin (ms)')
    ax[4].set(ylabel='DCC', title='DCC')
    ax[4].legend(frameon=False, fontsize=5.5)
    ax[5].axhline(1.5, color=MUTED, lw=0.6, ls=':')
    ax[5].axhline(2.0, color=MUTED, lw=0.6, ls=':')
    ax[5].set(ylabel='Exponent', title='τ (●) and α (■)')
    ax[6].axhline(1, color=MUTED, lw=0.6, ls='--')
    ax[6].set(ylabel='Decades', title='Size range of the fit')

    # H: covariance dispersion per probe
    for mouse in MICE:
        disp = res[mouse]['dispersion']
        for j, v in enumerate(disp.values()):
            wins = [w for w in v if w != 'n_units']
            ax[7].plot([float(w) for w in wins],
                       [v[w]['norm_var'] for w in wins], 'o-', ms=2,
                       color=MOUSE_COL[mouse], lw=0.6, alpha=0.7,
                       label=mouse if j == 0 else None)
    ax[7].set_xscale('log')
    ax[7].set_xticks([float(w) for w in wins], wins)
    ax[7].minorticks_off()
    ax[7].set(xlabel='Counting window (s)', ylabel='Normalized dispersion',
              title='Dispersion, per probe')
    ax[7].legend(frameon=False, fontsize=5.5, loc='upper left')

    # I-K: distance to criticality d2 (analysis/spikes/d2.py)
    d2 = {m: json.loads((RES / f'd2_{m}.json').read_text()) for m in MICE}
    z = np.load(RES / f'd2_{MAIN_MOUSE}.npz')
    t = z['t_center'] / 60
    c = MOUSE_COL[MAIN_MOUSE]
    ax_i.fill_between(t, z['d2'] - z['d2_se'], z['d2'] + z['d2_se'],
                      color=c, alpha=0.25, lw=0)
    ax_i.plot(t, z['d2'], color=c, lw=1, label='data, 60-s windows')
    ax_i.plot(t, z['d2_surrogate'], color=CONV, lw=0.8,
              label='Poisson surrogate')
    ax_i.axhline(d2[MAIN_MOUSE]['whole']['d2_yw'], color=INK, ls='--',
                 lw=0.8, label='whole recording')
    ax_i.set(xlabel='Time (min)', ylabel='d2 (bits per 40-ms bin)',
             ylim=(0, 0.115), title=f'Distance to criticality d2, '
             f'{MAIN_MOUSE}')
    ax_i.legend(frameon=False, fontsize=5.5, loc='upper center', ncol=3)
    for mouse in MICE:
        zz = np.load(RES / f'd2_{mouse}.npz')
        ax_j.plot(zz['rate_hz'] / 1e3, zz['d2'], '.', color=MOUSE_COL[mouse],
                  ms=1.5, alpha=0.5, label=mouse)
    ax_j.set(xlabel='Population rate (kHz)', ylabel='d2 (60-s windows)',
             title='d2 and firing rate')
    orders = (5, 10, 20)
    for mouse in MICE:
        ax_k.plot(orders, [d2[mouse]['bin_order'][f'40ms_order{n}']
                           for n in orders], 'o-', color=MOUSE_COL[mouse],
                  ms=3, lw=1)
    surr = np.mean([d2[m]['whole']['surrogate_mean'] for m in MICE])
    ax_k.axhline(surr, color=CONV, lw=0.8, ls=':')
    ax_k.text(20, surr, 'Poisson', color=MUTED, fontsize=5.5, ha='right',
              va='bottom')
    ax_k.set_ylim(0, surr * 1.15)
    ax_k.set(xscale='log', xlabel='AR model order',
             ylabel='d2 (whole recording)', title='d2 and model order')
    ax_k.set_xticks(orders, [str(n) for n in orders])
    ax_k.minorticks_off()

    for i, a in enumerate(ax + [ax_i, ax_j, ax_k]):
        a.text(-0.3 if i % 4 == 0 or i == 8 else -0.24, 1.13,
               'ABCDEFGHIJK'[i], transform=a.transAxes, fontsize=10,
               fontweight='bold', va='top')
    ax_i.texts[-1].set_x(-0.13)
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    TEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TEX_FIG_DIR / 'fig8_spikes.pdf')
    fig.savefig(TEX_FIG_DIR / 'fig8_spikes.png', dpi=200)
    print('wrote', TEX_FIG_DIR / 'fig8_spikes.pdf')


if __name__ == '__main__':
    main()
