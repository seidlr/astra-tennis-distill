"""Spectral flux transients, sample-domain leading edges and sustained sounds."""

import numpy as np
from scipy import ndimage

from . import scipy_lite  # exact stft/find_peaks without importing scipy.signal


def regions(mask, t, gap, minimum):
    """Merge short gaps, then reject regions shorter than minimum."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(t[idx]) > gap) + 1)
    return [
        (float(t[g[0]]), float(t[g[-1]]))
        for g in groups
        if t[g[-1]] - t[g[0]] >= minimum
    ]


def refine(x, centre, c):
    """Last crossing before the main attack in the smoothed raw waveform."""
    n = round(c.transient * c.rate)
    start = max(0, centre - n)
    samples = x[start : centre + round(c.window * c.rate / 2)]
    rms = np.sqrt(
        np.maximum(0, ndimage.uniform_filter1d(samples**2, round(c.envelope * c.rate)))
    )
    peak = centre - start - round(c.flux_lag * c.rate)
    peak = max(0, peak)
    peak += int(np.argmax(rms[peak:]))
    floor = np.percentile(rms[: peak + 1], c.floor_percentile)
    threshold = floor + c.onset_fraction * (rms[peak] - floor)
    crossings = np.flatnonzero(rms[:peak] < threshold)
    return (start + (int(crossings[-1]) + 1 if len(crossings) else peak)) / c.rate


def analyse(x, duration, c):
    out = dict(impulses=[], chirps=[], voices=[], crowd=[])
    n, hop = round(c.window * c.rate), round(c.hop * c.rate)
    if len(x) < n or not np.any(x):
        return out
    f, t, z = scipy_lite.stft(x, c.rate, n, n - hop)
    a = abs(z)
    del z
    eps = np.finfo(a.dtype).eps
    db = np.array(
        [
            10 * np.log10(np.sum(a[(f >= low) & (f < h)] ** 2, axis=0) + eps**2)
            for low, h in zip(c.bands, c.bands[1:])
        ]
    )
    floor = np.percentile(db, c.floor_percentile, axis=1)[:, None]
    lift = db - floor
    cent = (f @ a) / (a.sum(axis=0) + eps)
    width = np.sqrt(np.maximum(0, ((f * f) @ a) / (a.sum(axis=0) + eps) - cent**2))
    high = a[(f >= c.bands[3]) & (f < c.bands[-1])]
    flat = np.exp(np.mean(np.log(high + eps), axis=0)) / (np.mean(high, axis=0) + eps)
    vocal = a[(f >= c.bands[1]) & (f < c.bands[3])] ** 2
    tone = vocal.max(axis=0) / (vocal.sum(axis=0) + eps**2)
    lag = round(c.flux_lag / c.hop)
    flux = np.r_[np.zeros(lag), np.maximum(0, a[:, lag:] - a[:, :-lag]).sum(axis=0)]
    idx = scipy_lite.find_peaks(flux, round(c.peak_spacing / c.hop), np.percentile(flux, c.peak_percentile))
    norm = np.percentile(flux[idx], c.loud_percentile) if len(idx) else 1
    for i in idx:
        strength = flux[i] / max(eps, norm)
        rise = np.mean(db[:3, i] - db[:3, max(0, i - round(c.attack_lead / c.hop))])
        if (
            strength < c.bounce_strength
            or not c.impact_centroid[0] <= cent[i] <= c.impact_centroid[1]
        ):
            continue
        if width[i] < c.min_bandwidth:
            continue
        if strength >= c.hit_strength:
            kind = "hit"
        elif (
            rise >= c.attack_db
            and cent[i] <= c.bounce_centroid
            and db[0, i] - db[-1, i] >= c.bounce_tilt
        ):
            kind = "bounce"
        else:
            continue
        time = refine(x, round(t[i] * c.rate), c)
        if time <= duration:
            out["impulses"].append(
                dict(
                    t=time,
                    kind=kind,
                    strength=float(strength),
                    rise=float(rise),
                    centroid=float(cent[i]),
                    bandwidth=float(width[i]),
                    flatness=float(flat[i]),
                    tonality=float(tone[i]),
                    level=float(db[:, i].max()),
                )
            )
    # Require elevation across all four bands, not just the dominant pitch.
    loud = ndimage.percentile_filter(
        lift[1:], c.crowd_floor, size=(1, round(c.crowd_window / c.hop))
    ).min(axis=0)
    noise = (loud >= c.crowd_db) & (flat >= c.crowd_flatness)
    murmur = ndimage.percentile_filter(
        lift[1], c.floor_percentile, size=round(c.murmur_window / c.hop)
    )
    beds = regions(murmur >= c.murmur_db, t, c.murmur_gap, c.murmur_duration)
    for start, end in regions(noise, t, c.crowd_gap, c.crowd_duration):
        bed = next(((s, e) for s, e in beds if s <= start <= e), None)
        if bed is not None:
            span = (max(start - c.reaction_lead, bed[0]), max(end, bed[1]))
            if out["crowd"] and span[0] <= out["crowd"][-1][1]:
                span = (out["crowd"].pop()[0], span[1])
            out["crowd"].append(span)
        elif end - start >= c.murmur_duration:
            out["crowd"].append((start, end))
    chirp = (
        (np.max(lift[3:], axis=0) > c.chirp_db)
        & (cent > c.chirp_centroid)
        & (np.max(db[3:], axis=0) - np.max(db[1:3], axis=0) > c.chirp_tilt)
    )
    out["chirps"] = regions(chirp, t, c.chirp_gap, c.chirp_duration)
    voiced = (np.max(lift[1:3], axis=0) > c.grunt_db) & (tone > c.tonal)
    out["bass"] = regions(lift[0] > c.speech_bass, t, c.grunt_gap, c.grunt_duration)
    out["strong"] = regions(
        voiced & (np.max(lift[1:3], axis=0) > c.strong_voice),
        t,
        c.grunt_gap,
        c.grunt_duration,
    )
    out["voices"] = regions(voiced, t, c.grunt_gap, c.grunt_duration)
    return out
