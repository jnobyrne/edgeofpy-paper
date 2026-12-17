"""Avalanche analyses added after the pre-specified plans (exploratory):
channel subsampling (finite-size check) and shape collapse.

Events are detected
exactly as in criticality.avalanche_measures: peaks beyond +/-EVENT_SD,
with each channel's SD taken over the whole recording; avalanches are
detected within segments.
"""
import warnings

import edgeofpy as eop
import numpy as np

from criticality import EVENT_SD


def segment_events(data):
    """Binarized events, channels x samples x segments (int)."""
    n_chan, n_samp, n_seg = data.shape
    concat = data.transpose(0, 2, 1).reshape(n_chan, -1)
    events = eop.binarized_events(concat, threshold=EVENT_SD)
    return events.reshape(n_chan, n_seg, n_samp).transpose(0, 2, 1)


def avalanches(events, s_freq, bin_ms, chans=None):
    """Avalanches of all segments, optionally on a subset of channels."""
    ev = events if chans is None else events[chans]
    out = []
    for seg in range(ev.shape[2]):
        out.extend(eop.detect_avalanches(ev[:, :, seg], s_freq,
                                         max_iei=bin_ms / 1e3)[0])
    return out


def subsample(events, s_freq, bin_ms, n_list, n_draws, seed):
    """Sizes and durations for random channel subsets of each size in
    n_list (n_draws subsets each; one if n is the full set)."""
    rng = np.random.default_rng(seed)
    n_chan = events.shape[0]
    res = {}
    for n in n_list:
        sizes, durs = [], []
        for _ in range(1 if n >= n_chan else n_draws):
            chans = np.sort(rng.choice(n_chan, size=min(n, n_chan),
                                       replace=False))
            a = avalanches(events, s_freq, bin_ms, chans)
            sizes.append([x['size'] for x in a])
            durs.append([x['dur_bin'] for x in a])
        res[f'sizes_n{n}'] = np.concatenate(sizes).astype(np.int32)
        res[f'durs_n{n}'] = np.concatenate(durs).astype(np.int32)
    return res


def pack_profiles(avls):
    """Avalanche profiles as two flat arrays (for saving)."""
    return dict(prof_dur=np.array([a['dur_bin'] for a in avls], np.int32),
                prof_size=np.array([a['size'] for a in avls], np.int32),
                prof_flat=np.concatenate([a['profile'] for a in avls])
                .astype(np.int16))


def unpack_profiles(z):
    """Inverse of pack_profiles: list of dicts usable by edgeofpy."""
    durs, sizes, flat = z['prof_dur'], z['prof_size'], z['prof_flat']
    ends = np.cumsum(durs)
    return [dict(dur_bin=int(d), size=int(s), profile=flat[e - d:e])
            for d, s, e in zip(durs, sizes, ends)]


def collapse(avls, n_boot=0, seed=0):
    """fit_shape_collapse with the package defaults; summary dict.

    gamma_vs_third is |third - 1 - gamma| over the collapse durations, a
    check of the collapse (called dcc_collapse in edgeofpy < 0.3.0; from
    0.3.0, dcc_collapse compares gamma with tau and alpha instead).
    """
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = eop.fit_shape_collapse(avls, n_boot=n_boot, rand_seed=seed)
    out = dict(gamma=float(r['gamma']), third=float(r['third']),
               gamma_vs_third=float(abs(r['third'] - 1 - r['gamma'])),
               collapse_error=float(r['collapse_error']),
               n_durations=int(len(r['durations'])),
               max_duration=int(r['durations'].max()),
               n_avalanches_used=int(r['n_avalanches_used']),
               gamma_by_min_dur={str(k): float(v) for k, v in
                                 r['gamma_by_min_dur'].items()},
               warnings=sorted({str(x.message)[:100] for x in w}))
    if n_boot:
        out['gamma_ci'] = [float(v) for v in r['gamma_ci']]
        b = np.abs(r['boot']['third'] - 1 - r['boot']['gamma'])
        out['gamma_vs_third_ci'] = [float(v) for v in
                                    np.nanpercentile(b, [2.5, 97.5])]
    return out, r
