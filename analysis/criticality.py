"""Criticality measures for the propofol EEG analysis (propofol/).
Inputs are cleaned data arrays, channels x samples x segments
(microvolts).
"""
import warnings

import numpy as np
import scipy.signal as ss

import edgeofpy as eop

EVENT_SD = 2.0
ALPHA = (8.0, 13.0)
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
         'beta': (13, 30)}
K_LOWPASS, K_SFREQ = 4.0, 125.0
N_UNITS_LAMBDA = 10_000      # illustration only; norm_var does not use N


def bandpass(x, band, s_freq):
    sos = ss.butter(4, band, btype='bandpass', fs=s_freq, output='sos')
    return ss.sosfiltfilt(sos, x, axis=-1)


def avalanche_measures(data, s_freq, bins_ms):
    """Events over the concatenated segments (thresholds from the whole
    recording), avalanches within segments, for each bin."""
    n_chan, n_samp, n_seg = data.shape
    concat = data.transpose(0, 2, 1).reshape(n_chan, -1)
    events = eop.binarized_events(concat, threshold=EVENT_SD)
    events = events.reshape(n_chan, n_seg, n_samp).transpose(0, 2, 1)
    out, avl = {}, {}
    all_iei = []
    for seg in range(n_seg):
        idx = np.flatnonzero(events[:, :, seg].sum(axis=0))
        all_iei.append(np.diff(idx))
    out['mean_iei_ms'] = float(np.mean(np.concatenate(all_iei)) / s_freq
                               * 1e3)
    out['event_rate_hz'] = float(events.sum() / (n_chan * n_samp * n_seg)
                                 * s_freq)
    for b in bins_ms:
        avls = []
        chi = []
        for seg in range(n_seg):
            a = eop.detect_avalanches(events[:, :, seg], s_freq,
                                      max_iei=b / 1e3)[0]
            avls.extend(a)
            counts = eop.time_bin_events(events[:, :, seg],
                                         int(round(b / 1e3 * s_freq)))
            chi.append(eop.susceptibility(counts, n_units=n_chan)[0])
        sizes = np.array([a['size'] for a in avls])
        durs = np.array([a['dur_bin'] for a in avls])
        n_ch = np.array([a['n_chan'] for a in avls])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            br = eop.avl_branching_ratio(avls)
        out[f'bin{b}'] = dict(
            n_avalanches=int(len(avls)), branching_ratio=float(br),
            susceptibility=float(np.mean(chi)),
            frac_all_channels=float(np.mean(n_ch == n_chan)) if len(avls)
            else np.nan,
            max_size=int(sizes.max()) if len(avls) else 0)
        avl[f'sizes_{b}'] = sizes
        avl[f'durs_{b}'] = durs
    return out, avl


def synchrony_measures(data, s_freq):
    res = {'pcf': [], 'pli': [], 'ple': [], 'gls': []}
    for seg in range(data.shape[2]):
        x = bandpass(data[:, :, seg], ALPHA, s_freq)
        res['pcf'].append(eop.pcf(x)[0])
        res['pli'].append(eop.pli(x))
        res['ple'].append(eop.ple(x, 3, 1))
        c = eop.complex_phase_relationship(x, s_freq=s_freq,
                                           win_dur=8 / ALPHA[1])
        locked = eop.phase_locking(c)
        del c
        res['gls'].append(np.nanmean(eop.global_lability(
            locked, s_freq, delta_t_sec=1.0)))
    return dict(pcf=float(np.median(res['pcf'])),
                pli=float(np.mean(res['pli'])),
                ple=float(np.mean(res['ple'])),
                gls=float(np.mean(res['gls'])))


def chaos_k(data, s_freq, ch_names, picks_names):
    picks = [ch_names.index(c) for c in picks_names]
    sos = ss.butter(4, K_LOWPASS, btype='lowpass', fs=s_freq, output='sos')
    step = int(round(s_freq / K_SFREQ))
    ks = []
    for seg in range(data.shape[2]):
        x = ss.sosfiltfilt(sos, data[picks, :, seg], axis=-1)
        x = ss.resample_poly(x, 1, step, axis=-1)
        for ch in range(x.shape[0]):
            ks.append(eop.chaos_pipeline(x[ch], denoise=True))
    return float(np.nanmedian(ks))


def covariance_dispersion(data, s_freq):
    concat = data.transpose(0, 2, 1).reshape(data.shape[0], -1)
    lam, norm_var = eop.lambda_max(concat, s_freq, N=N_UNITS_LAMBDA,
                                   trial_len_sec=data.shape[1] / s_freq)[:2]
    return float(norm_var), float(lam)


def band_power(data, s_freq):
    f, p = ss.welch(data, fs=s_freq, nperseg=int(2 * s_freq), axis=1)
    p = p.mean(axis=(0, 2))  # mean over channels and segments
    return {k: float(np.trapz(p[(f >= lo) & (f < hi)],
                              f[(f >= lo) & (f < hi)]))
            for k, (lo, hi) in BANDS.items()}
